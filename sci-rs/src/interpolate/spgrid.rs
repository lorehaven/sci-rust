//! FITPACK's `spgrid` (smoothing and interpolating spline surfaces on the sphere for data on a rectangular
//! `(u, v)` grid), ported routine by routine from the C source of SciPy 1.18.1: `fpspgr`, `fpopsp`, `fpgrsp`, `fpknot`,
//! `fpbacp`, `fpcyt1`, `fpcyt2` and `fpsysy`, with `RectSphereBivariateSpline`.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::cognitive_complexity)]
#![allow(unused_assignments)]
#![allow(clippy::explicit_counter_loop)]
#![allow(clippy::manual_memcpy)]

use std::f64::consts::PI;

use super::bivariate::bisplev;
use super::surfit::{fpback, fpbspl, fpdisc, fpgivs, fprati, fprota};
use crate::{ErrorKind, NumError, Result};

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

/// Back substitution for the periodic banded system of `fpgrsp` (solution overwrites `zc`).
fn fpbacp(a: &[f64], b: &[f64], zc: &mut [f64], n: usize, k: usize, nest: usize) {
    let z: Vec<f64> = zc.to_vec();
    let c = zc;
    let mut l = n;
    for i in 1..=k {
        let mut store = z[l - 1];
        let j = k + 2 - i;
        if i != 1 {
            let mut l0 = l;
            for l1 in j..=k {
                l0 += 1;
                store -= c[l0 - 1] * b[(l - 1) + (l1 - 1) * nest];
            }
        }
        c[l - 1] = store / b[(l - 1) + (j - 2) * nest];
        l -= 1;
        if l == 0 {
            return;
        }
    }
    let n2 = n - k;
    for i in 1..=n2 {
        let mut store = z[i - 1];
        let mut l = n2;
        for j in 1..=k {
            l += 1;
            store -= c[l - 1] * b[(i - 1) + (j - 1) * nest];
        }
        c[i - 1] = store;
    }
    let mut i = n2;
    c[i - 1] /= a[i - 1];
    if i == 1 {
        return;
    }
    for j in 2..=n2 {
        i -= 1;
        let mut store = c[i - 1];
        let i1 = if j <= k { j - 1 } else { k };
        let mut l = i;
        for l0 in 1..=i1 {
            l += 1;
            store -= c[l - 1] * a[(i - 1) + l0 * nest];
        }
        c[i - 1] = store / a[i - 1];
    }
}

/// `(L U)` decomposition of a cyclic tridiagonal matrix.
fn fpcyt1(a: &mut [f64], n: usize, nn: usize) {
    let mut beta = 1.0 / a[nn];
    let mut gamma = a[(n - 1) + 2 * nn];
    let mut teta = a[0];
    teta *= beta;
    a[3 * nn] = beta;
    a[4 * nn] = gamma;
    a[5 * nn] = teta;
    let mut sum = gamma * teta;
    for i in 2..=n.saturating_sub(2) {
        let v = a[(i - 2) + 2 * nn] * beta;
        let aa = a[i - 1];
        beta = 1.0 / (a[(i - 1) + nn] - aa * v);
        gamma = -gamma * v;
        teta = -teta * aa * beta;
        a[(i - 1) + 3 * nn] = beta;
        a[(i - 1) + 4 * nn] = gamma;
        a[(i - 1) + 5 * nn] = teta;
        sum += gamma * teta;
    }
    let v = a[(n - 3) + 2 * nn] * beta;
    let aa = a[n - 2];
    beta = 1.0 / (a[(n - 2) + nn] - aa * v);
    gamma = a[n - 1] - gamma * v;
    teta = (a[(n - 2) + 2 * nn] - teta * aa) * beta;
    a[(n - 2) + 3 * nn] = beta;
    a[(n - 2) + 4 * nn] = gamma;
    a[(n - 2) + 5 * nn] = teta;
    a[(n - 1) + 3 * nn] = 1.0 / (a[(n - 1) + nn] - (sum + gamma * teta));
}

/// Solves the decomposed cyclic tridiagonal system in place (`bc` holds the right-hand side, then the solution).
fn fpcyt2(a: &[f64], n: usize, bc: &mut [f64], nn: usize) {
    let b: Vec<f64> = bc.to_vec();
    let c = bc;
    c[0] = b[0] * a[3 * nn];
    let mut sum = c[0] * a[4 * nn];
    for i in 1..n - 1 {
        c[i] = (b[i] - a[i] * c[i - 1]) * a[i + 3 * nn];
        sum += c[i] * a[i + 4 * nn];
    }
    let cc = (b[n - 1] - sum) * a[(n - 1) + 3 * nn];
    c[n - 1] = cc;
    c[n - 2] -= cc * a[(n - 2) + 5 * nn];
    let mut j = n - 1;
    for _ in 3..=n {
        let j1 = j - 1;
        c[j1 - 1] = c[j1 - 1]
            - c[j - 1] * a[(j1 - 1) + 2 * nn] * a[(j1 - 1) + 3 * nn]
            - cc * a[(j1 - 1) + 5 * nn];
        j = j1;
    }
}

/// Solves a symmetric system of at most six unknowns by an `L D L'` decomposition (matrix stride 6).
fn fpsysy(a: &mut [f64], n: usize, g: &mut [f64]) {
    g[0] /= a[0];
    if n == 1 {
        return;
    }
    for k in 1..n {
        a[k] /= a[0];
    }
    for i in 2..=n {
        for k in i..=n {
            let mut fac = a[k - 1 + (i - 1) * 6];
            for j in 1..i {
                fac -= a[j - 1 + (j - 1) * 6] * a[k - 1 + (j - 1) * 6] * a[i - 1 + (j - 1) * 6];
            }
            a[k - 1 + (i - 1) * 6] = fac;
            if k > i {
                a[k - 1 + (i - 1) * 6] = fac / a[i - 1 + (i - 1) * 6];
            }
        }
    }
    for i in 2..=n {
        let mut fac = g[i - 1];
        for j in 1..i {
            fac -= g[j - 1] * a[j - 1 + (j - 1) * 6] * a[i - 1 + (j - 1) * 6];
        }
        g[i - 1] = fac / a[i - 1 + (i - 1) * 6];
    }
    let mut i = n;
    for _ in 2..=n {
        i -= 1;
        let mut fac = g[i - 1];
        for k in (i + 1)..=n {
            fac -= g[k - 1] * a[k - 1 + (i - 1) * 6];
        }
        g[i - 1] = fac;
    }
}

/// Adds a knot at the data point `x[nrx]` in the interval with the largest `fpint`.
fn fpknot(
    x: &[f64],
    t: &mut [f64],
    n: &mut usize,
    fpint: &mut [f64],
    nrdata: &mut [usize],
    nrint: &mut usize,
    istart: usize,
) {
    let k = (*n - *nrint - 1) / 2;
    let mut fpmax = 0.0_f64;
    let mut jbegin = istart;
    let mut iserr = true;
    let (mut number, mut maxpt, mut maxbeg) = (0usize, 0usize, 0usize);
    for j in 1..=*nrint {
        let jpoint = nrdata[j - 1];
        if !(fpmax >= fpint[j - 1] || jpoint == 0) {
            iserr = false;
            fpmax = fpint[j - 1];
            number = j;
            maxpt = jpoint;
            maxbeg = jbegin;
        }
        jbegin += jpoint + 1;
    }
    if iserr {
        *n += 1;
        *nrint += 1;
        return;
    }
    let ihalf = maxpt / 2 + 1;
    let nrx = maxbeg + ihalf;
    let next = number + 1;
    if next <= *nrint {
        for j in next..=*nrint {
            let jj = next + *nrint - j;
            fpint[jj] = fpint[jj - 1];
            nrdata[jj] = nrdata[jj - 1];
            let jk = jj + k;
            t[jk] = t[jk - 1];
        }
    }
    nrdata[number - 1] = ihalf - 1;
    nrdata[next - 1] = maxpt - ihalf;
    let am = maxpt as f64;
    let mut an = nrdata[number - 1] as f64;
    fpint[number - 1] = fpmax * an / am;
    an = nrdata[next - 1] as f64;
    fpint[next - 1] = fpmax * an / am;
    let jk = next + k;
    t[jk - 1] = x[nrx - 1];
    *n += 1;
    *nrint += 1;
}

/// The data grid and the work arrays of `fpgrsp`/`fpopsp` (the pole-condition solver of `spgrid`).
struct Gr<'a> {
    u: &'a [f64],
    mu: usize,
    v: &'a [f64],
    mv: usize,
    r: &'a [f64],
    spu: Vec<f64>,
    spv: Vec<f64>,
    right: Vec<f64>,
    q: Vec<f64>,
    au: Vec<f64>,
    av1: Vec<f64>,
    av2: Vec<f64>,
    bu: Vec<f64>,
    bv: Vec<f64>,
    a0: Vec<f64>,
    a1: Vec<f64>,
    b0: Vec<f64>,
    b1: Vec<f64>,
    c0: Vec<f64>,
    c1: Vec<f64>,
    cosi: Vec<f64>,
    nru: Vec<usize>,
    nrv: Vec<usize>,
}

/// The sums of squared residuals reported by `fpgrsp`: total and per knot interval.
struct Resid {
    fp: f64,
    fpu: Vec<f64>,
    fpv: Vec<f64>,
}

/// `fpgrsp` (with the flags `ifsu = ifsv = ifbu = ifbv = 0` that `fpspgr` always passes): the least-squares
/// (`p <= 0`) or smoothing spline for given pole derivatives `dr`; returns `sq`. `c` receives the coefficients
/// (unless `iback`).
fn fpgrsp(
    g: &mut Gr<'_>,
    iback: bool,
    dr: &[f64],
    iop0: usize,
    iop1: usize,
    tu: &[f64],
    nu: usize,
    tv: &[f64],
    nv: usize,
    p: f64,
    c: &mut [f64],
    res: &mut Resid,
) -> f64 {
    let (mu, mv) = (g.mu, g.mv);
    let (u, v, r) = (g.u, g.v, g.r);
    let nu4 = nu - 4;
    let nu7 = nu - 7;
    let nu8 = nu - 8;
    let nv4 = nv - 4;
    let nv7 = nv - 7;
    let nv8 = nv - 8;
    let nv11 = nv as i64 - 11;
    let nuu = nu4 - iop0 - iop1 - 2;
    let pinv = if p > 0.0 { 1.0 / p } else { 0.0 };
    let mut h = [0.0_f64; 5];
    let mut h1 = [0.0_f64; 5];
    let mut h2 = [0.0_f64; 4];
    let mut sq = 0.0_f64;

    // observation matrix spu
    {
        let mut l = 4usize;
        let mut l1 = 5usize;
        let mut number = 0usize;
        for it in 1..=mu {
            let arg = u[it - 1];
            while !(arg < tu[l1 - 1] || l == nu4) {
                l = l1;
                l1 = l + 1;
                number += 1;
            }
            fpbspl(tu, 3, arg, l, &mut h);
            for i in 1..=4 {
                g.spu[(it - 1) + (i - 1) * mu] = h[i - 1];
            }
            g.nru[it - 1] = number;
        }
    }
    // spv
    {
        let mut l = 4usize;
        let mut l1 = 5usize;
        let mut number = 0usize;
        for it in 1..=mv {
            let arg = v[it - 1];
            while !(arg < tv[l1 - 1] || l == nv4) {
                l = l1;
                l1 = l + 1;
                number += 1;
            }
            fpbspl(tv, 3, arg, l, &mut h);
            for i in 1..=4 {
                g.spv[(it - 1) + (i - 1) * mv] = h[i - 1];
            }
            g.nrv[it - 1] = number;
        }
        if iop0 != 0 || iop1 != 0 {
            for i in 1..=nv4 {
                g.cosi[(i - 1) * 2] = 0.0;
                g.cosi[1 + (i - 1) * 2] = 0.0;
            }
            if nv7 >= 4 {
                for i in 1..=nv7 {
                    let l = i + 3;
                    let arg = tv[l - 1];
                    fpbspl(tv, 3, arg, l, &mut h);
                    for j in 1..=3 {
                        g.av1[(i - 1) + (j - 1) * nv] = h[j - 1];
                    }
                    g.cosi[(i - 1) * 2] = arg.cos();
                    g.cosi[1 + (i - 1) * 2] = arg.sin();
                }
                fpcyt1(&mut g.av1, nv7, nv);
                for j in 1..=2 {
                    for i in 1..=nv7 {
                        g.right[i - 1] = g.cosi[(j - 1) + (i - 1) * 2];
                    }
                    fpcyt2(&g.av1, nv7, &mut g.right, nv);
                    for i in 1..=nv7 {
                        g.cosi[(j - 1) + i * 2] = g.right[i - 1];
                    }
                    g.cosi[j - 1] = g.cosi[(j - 1) + nv7 * 2];
                    g.cosi[(j - 1) + (nv7 + 1) * 2] = g.cosi[(j - 1) + 2];
                    g.cosi[(j - 1) + (nv4 - 1) * 2] = g.cosi[(j - 1) + 2 * 2];
                }
            }
        }
    }
    if p > 0.0 {
        if nu8 != 0 {
            fpdisc(tu, nu, 5, &mut g.bu, nu);
        }
        if nv8 != 0 {
            fpdisc(tv, nv, 5, &mut g.bv, nv);
        }
    }
    let dr01 = dr[0];
    let dr11 = dr[3];
    for i in 1..=mv {
        g.a0[(i - 1) * 2] = dr01;
        g.a1[(i - 1) * 2] = dr11;
    }
    if nv8 != 0 && p > 0.0 {
        for i in 1..=nv8 {
            g.b0[(i - 1) * 2] = 0.0;
            g.b1[(i - 1) * 2] = 0.0;
        }
    }
    let mut mvv = mv;
    if iop0 != 0 {
        let fac = (tu[4] - tu[3]) / 3.0;
        let dr02 = dr[1] * fac;
        let dr03 = dr[2] * fac;
        for i in 1..=nv4 {
            g.c0[i - 1] = dr01 + dr02 * g.cosi[(i - 1) * 2] + dr03 * g.cosi[1 + (i - 1) * 2];
        }
        for i in 1..=mv {
            let mut number = g.nrv[i - 1];
            let mut fac = 0.0_f64;
            for j in 1..=4 {
                number += 1;
                fac += g.c0[number - 1] * g.spv[(i - 1) + (j - 1) * mv];
            }
            g.a0[1 + (i - 1) * 2] = fac;
        }
        if nv8 != 0 && p > 0.0 {
            for i in 1..=nv8 {
                let mut number = i;
                let mut fac = 0.0_f64;
                for j in 1..=5 {
                    fac += g.c0[number - 1] * g.bv[(i - 1) + (j - 1) * nv];
                    number += 1;
                }
                g.b0[1 + (i - 1) * 2] = fac * pinv;
            }
        }
        mvv = mv + nv8;
    }
    if iop1 != 0 {
        let fac = (tu[nu4 - 1] - tu[nu4]) / 3.0;
        let dr12 = dr[4] * fac;
        let dr13 = dr[5] * fac;
        for i in 1..=nv4 {
            g.c1[i - 1] = dr11 + dr12 * g.cosi[(i - 1) * 2] + dr13 * g.cosi[1 + (i - 1) * 2];
        }
        for i in 1..=mv {
            let mut number = g.nrv[i - 1];
            let mut fac = 0.0_f64;
            for j in 1..=4 {
                number += 1;
                fac += g.c1[number - 1] * g.spv[(i - 1) + (j - 1) * mv];
            }
            g.a1[1 + (i - 1) * 2] = fac;
        }
        if nv8 != 0 && p > 0.0 {
            for i in 1..=nv8 {
                let mut number = i;
                let mut fac = 0.0_f64;
                for j in 1..=5 {
                    fac += g.c1[number - 1] * g.bv[(i - 1) + (j - 1) * nv];
                    number += 1;
                }
                g.b1[1 + (i - 1) * 2] = fac * pinv;
            }
        }
        mvv = mv + nv8;
    }

    // matrices auu and qq
    let l = mvv * nuu;
    sq = 0.0;
    if l != 0 {
        for i in 1..=l {
            g.q[i - 1] = 0.0;
        }
        for i in 1..=nuu {
            for j in 1..=5 {
                g.au[(i - 1) + (j - 1) * nu] = 0.0;
            }
        }
    }
    let mut l = 0usize;
    let mut nrold = 0usize;
    let mut n1 = nrold + 1;
    for it in 1..=mu {
        let number = g.nru[it - 1];
        loop {
            for j in 1..=mvv {
                g.right[j - 1] = 0.0;
            }
            let (mut i0, mut i1);
            if nrold == number {
                for j in 1..=4 {
                    h[j - 1] = g.spu[(it - 1) + (j - 1) * mu];
                }
                for j in 1..=mv {
                    l += 1;
                    g.right[j - 1] = r[l - 1];
                }
                i0 = 1usize;
                i1 = 4usize;
            } else {
                if p <= 0.0 {
                    nrold = n1;
                    n1 += 1;
                    continue;
                }
                for j in 1..=5 {
                    h[j - 1] = g.bu[(n1 - 1) + (j - 1) * nu] * pinv;
                }
                i0 = 1;
                i1 = 5;
            }
            let mut j0 = n1;
            let mut j1 = nu7 - number;
            while j0 - 1 <= iop0 {
                let fac0 = h[i0 - 1];
                for j in 1..=mv {
                    g.right[j - 1] -= fac0 * g.a0[(j0 - 1) + (j - 1) * 2];
                }
                if mv != mvv {
                    let mut j = mv;
                    for jj in 1..=nv8 {
                        j += 1;
                        g.right[j - 1] -= fac0 * g.b0[(j0 - 1) + (jj - 1) * 2];
                    }
                }
                j0 += 1;
                i0 += 1;
            }
            while j1 - 1 <= iop1 {
                let fac1 = h[i1 - 1];
                for j in 1..=mv {
                    g.right[j - 1] -= fac1 * g.a1[(j1 - 1) + (j - 1) * 2];
                }
                if mv != mvv {
                    let mut j = mv;
                    for jj in 1..=nv8 {
                        j += 1;
                        g.right[j - 1] -= fac1 * g.b1[(j1 - 1) + (jj - 1) * 2];
                    }
                }
                j1 += 1;
                i1 -= 1;
            }
            let mut irot = (nrold as i64 - iop0 as i64 - 1).max(0) as usize;
            if i0 <= i1 {
                for i in i0..=i1 {
                    irot += 1;
                    let piv = h[i - 1];
                    if piv == 0.0 {
                        continue;
                    }
                    let (co, si) = fpgivs(piv, &mut g.au[irot - 1]);
                    let mut iq = (irot - 1) * mvv;
                    for j in 1..=mvv {
                        iq += 1;
                        fprota(co, si, &mut g.right[j - 1], &mut g.q[iq - 1]);
                    }
                    if i != i1 {
                        let mut i2 = 1usize;
                        for j in (i + 1)..=i1 {
                            i2 += 1;
                            fprota(co, si, &mut h[j - 1], &mut g.au[(irot - 1) + (i2 - 1) * nu]);
                        }
                    }
                }
            }
            for j in 1..=mvv {
                sq += g.right[j - 1] * g.right[j - 1];
            }
            if nrold == number {
                break;
            }
            nrold = n1;
            n1 += 1;
        }
    }

    // finish: coefficients from the pole conditions and the residual sums
    let finish = |g: &Gr<'_>, c: &mut [f64], res: &mut Resid| {
        res.fp = 0.0;
        for i in 1..=nu {
            res.fpu[i - 1] = 0.0;
        }
        for i in 1..=nv {
            res.fpv[i - 1] = 0.0;
        }
        let mut ir = 0usize;
        let mut nroldu = 0usize;
        for i1 in 1..=mu {
            let numu = g.nru[i1 - 1];
            let numu1 = numu + 1;
            let mut nroldv = 0usize;
            for i2 in 1..=mv {
                let numv = g.nrv[i2 - 1];
                let numv1 = numv + 1;
                ir += 1;
                let mut term = 0.0_f64;
                let mut k1 = numu * nv4 + numv;
                for l1 in 1..=4 {
                    let mut k2 = k1;
                    let fac = g.spu[(i1 - 1) + (l1 - 1) * mu];
                    for l2 in 1..=4 {
                        k2 += 1;
                        term += fac * g.spv[(i2 - 1) + (l2 - 1) * mv] * c[k2 - 1];
                    }
                    k1 += nv4;
                }
                term = (r[ir - 1] - term) * (r[ir - 1] - term);
                res.fp += term;
                res.fpu[numu1 - 1] += term;
                res.fpv[numv1 - 1] += term;
                let fac = term * 0.5;
                if numv != nroldv {
                    res.fpv[numv1 - 1] -= fac;
                    res.fpv[numv - 1] += fac;
                }
                nroldv = numv;
                if numu != nroldu {
                    res.fpu[numu1 - 1] -= fac;
                    res.fpu[numu - 1] += fac;
                }
            }
            nroldu = numu;
        }
    };

    if nuu == 0 {
        let ncof = nu4 * nv4;
        let mut j = ncof;
        for l in 1..=nv4 {
            g.q[l - 1] = dr01;
            g.q[j - 1] = dr11;
            j -= 1;
        }
        let mut i = nv4;
        if iop0 != 0 {
            for l in 1..=nv4 {
                i += 1;
                g.q[i - 1] = g.c0[l - 1];
            }
        }
        if iop1 != 0 {
            for l in 1..=nv4 {
                i += 1;
                g.q[i - 1] = g.c1[l - 1];
            }
        }
        c[..ncof].copy_from_slice(&g.q[..ncof]);
        finish(g, c, res);
        return sq;
    }

    // matrix avv and the columns of g
    let ncof = nuu * nv7;
    for i in 1..=ncof {
        c[i - 1] = 0.0;
    }
    for i in 1..=nv4 {
        g.av1[(i - 1) + 4 * nv] = 0.0;
        for j in 1..=4 {
            g.av1[(i - 1) + (j - 1) * nv] = 0.0;
            g.av2[(i - 1) + (j - 1) * nv] = 0.0;
        }
    }
    let mut jper = 0;
    let mut nrold = 0usize;
    for it in 1..=mv {
        let number = g.nrv[it - 1];
        loop {
            if nrold == number {
                h[4] = 0.0;
                for j in 1..=4 {
                    h[j - 1] = g.spv[(it - 1) + (j - 1) * mv];
                }
                let mut l = it;
                for j in 1..=nuu {
                    g.right[j - 1] = g.q[l - 1];
                    l += mvv;
                }
            } else {
                if p <= 0.0 {
                    nrold += 1;
                    continue;
                }
                let n1 = nrold + 1;
                for j in 1..=5 {
                    h[j - 1] = g.bv[(n1 - 1) + (j - 1) * nv] * pinv;
                }
                for j in 1..=nuu {
                    g.right[j - 1] = 0.0;
                }
                if mv != mvv {
                    let mut l = mv + n1;
                    for j in 1..=nuu {
                        g.right[j - 1] = g.q[l - 1];
                        l += mvv;
                    }
                }
            }
            if (nrold as i64) < nv11 {
                let mut irot = nrold;
                for i in 1..=5 {
                    irot += 1;
                    let piv = h[i - 1];
                    if piv == 0.0 {
                        continue;
                    }
                    let (co, si) = fpgivs(piv, &mut g.av1[irot - 1]);
                    let mut ic = irot;
                    for j in 1..=nuu {
                        fprota(co, si, &mut g.right[j - 1], &mut c[ic - 1]);
                        ic += nv7;
                    }
                    if i == 5 {
                        continue;
                    }
                    let mut i2 = 1usize;
                    for j in (i + 1)..=5 {
                        i2 += 1;
                        fprota(
                            co,
                            si,
                            &mut h[j - 1],
                            &mut g.av1[(irot - 1) + (i2 - 1) * nv],
                        );
                    }
                }
                for i in 1..=nuu {
                    sq += g.right[i - 1] * g.right[i - 1];
                }
            } else {
                if jper == 0 {
                    let mut jk = nv11 + 1;
                    for i in 1..=4 {
                        let mut ik = jk;
                        for j in 1..=5 {
                            if ik <= 0 {
                                break;
                            }
                            g.av2[(ik as usize - 1) + (i - 1) * nv] =
                                g.av1[(ik as usize - 1) + (j - 1) * nv];
                            ik -= 1;
                        }
                        jk += 1;
                    }
                    jper = 1;
                }
                for i in 0..4 {
                    h1[i] = 0.0;
                    h2[i] = 0.0;
                }
                h1[4] = 0.0;
                let mut j = nrold as i64 - nv11;
                for i in 1..=5 {
                    j += 1;
                    let mut l0 = j;
                    loop {
                        let l1 = l0 - 4;
                        if l1 <= 0 {
                            h2[l0 as usize - 1] += h[i - 1];
                            break;
                        }
                        if l1 <= nv11 {
                            h1[l1 as usize - 1] = h[i - 1];
                            break;
                        }
                        l0 = l1 - nv11;
                    }
                }
                if nv11 > 0 {
                    let nv11u = nv11 as usize;
                    for j in 1..=nv11u {
                        let piv = h1[0];
                        let i2 = (nv11u - j).min(4);
                        if piv != 0.0 {
                            let (co, si) = fpgivs(piv, &mut g.av1[j - 1]);
                            let mut ic = j;
                            for i in 1..=nuu {
                                fprota(co, si, &mut g.right[i - 1], &mut c[ic - 1]);
                                ic += nv7;
                            }
                            for i in 1..=4 {
                                fprota(co, si, &mut h2[i - 1], &mut g.av2[(j - 1) + (i - 1) * nv]);
                            }
                            if i2 != 0 {
                                for i in 1..=i2 {
                                    fprota(co, si, &mut h1[i], &mut g.av1[(j - 1) + i * nv]);
                                }
                            }
                        }
                        for i in 1..=i2 {
                            h1[i - 1] = h1[i];
                        }
                        h1[i2] = 0.0;
                    }
                }
                for j in 1..=4usize {
                    let ij = nv11 + j as i64;
                    if ij <= 0 {
                        continue;
                    }
                    let ij = ij as usize;
                    let piv = h2[j - 1];
                    if piv == 0.0 {
                        continue;
                    }
                    let (co, si) = fpgivs(piv, &mut g.av2[(ij - 1) + (j - 1) * nv]);
                    let mut ic = ij;
                    for i in 1..=nuu {
                        fprota(co, si, &mut g.right[i - 1], &mut c[ic - 1]);
                        ic += nv7;
                    }
                    if j != 4 {
                        for i in (j + 1)..=4 {
                            fprota(co, si, &mut h2[i - 1], &mut g.av2[(ij - 1) + (i - 1) * nv]);
                        }
                    }
                }
                for i in 1..=nuu {
                    sq += g.right[i - 1] * g.right[i - 1];
                }
            }
            if nrold == number {
                break;
            }
            nrold += 1;
        }
    }
    if iback {
        return sq;
    }
    // backward substitution
    let mut k = 1usize;
    for _ in 1..=nuu {
        fpbacp(&g.av1, &g.av2, &mut c[k - 1..k - 1 + nv7], nv7, 4, nv);
        k += nv7;
    }
    let mut k = 0usize;
    for _ in 1..=nv7 {
        k += 1;
        let mut l = k;
        for i in 1..=nuu {
            g.right[i - 1] = c[l - 1];
            l += nv7;
        }
        let z: Vec<f64> = g.right[..nuu].to_vec();
        fpback(&g.au, &z, nuu, 5, &mut g.right, nu);
        l = k;
        for i in 1..=nuu {
            c[l - 1] = g.right[i - 1];
            l += nv7;
        }
    }
    let ncof = nu4 * nv4;
    let mut j = ncof;
    for l in 1..=nv4 {
        g.q[l - 1] = dr01;
        g.q[j - 1] = dr11;
        j -= 1;
    }
    let mut i = nv4;
    let mut j = 0usize;
    if iop0 != 0 {
        for l in 1..=nv4 {
            i += 1;
            g.q[i - 1] = g.c0[l - 1];
        }
    }
    if nuu != 0 {
        for _ in 1..=nuu {
            let ii = i;
            for _ in 1..=nv7 {
                i += 1;
                j += 1;
                g.q[i - 1] = c[j - 1];
            }
            let mut ii = ii;
            for _ in 1..=3 {
                ii += 1;
                i += 1;
                g.q[i - 1] = g.q[ii - 1];
            }
        }
    }
    if iop1 != 0 {
        for l in 1..=nv4 {
            i += 1;
            g.q[i - 1] = g.c1[l - 1];
        }
    }
    c[..ncof].copy_from_slice(&g.q[..ncof]);
    finish(g, c, res);
    sq
}

/// `fpopsp`: the spline for the best pole derivatives `dr` (optimised when not all are given). Returns the spline's
/// coefficients in `c`, the residuals in `res`.
fn fpopsp(
    g: &mut Gr<'_>,
    r0: f64,
    r1: f64,
    dr: &mut [f64],
    iopt: &[i32; 3],
    ider: &[i32; 4],
    tu: &[f64],
    nu: usize,
    tv: &[f64],
    nv: usize,
    p: f64,
    step: &[f64],
    c: &mut [f64],
    res: &mut Resid,
) {
    let iop0 = iopt[1] as usize;
    let iop1 = iopt[2] as usize;
    let id0 = ider[0];
    let id1 = ider[2];
    let mut sq = fpgrsp(g, false, dr, iop0, iop1, tu, nu, tv, nv, p, c, res);
    let mut sq0 = 0.0_f64;
    let mut sq1 = 0.0_f64;
    if id0 == 0 {
        sq0 = (r0 - dr[0]) * (r0 - dr[0]);
    }
    if id1 == 0 {
        sq1 = (r1 - dr[3]) * (r1 - dr[3]);
    }
    sq = sq + sq0 + sq1;
    if sq <= 0.0 {
        return;
    }
    if step[0] <= 0.0 && step[1] <= 0.0 {
        return;
    }
    let mut drr = [0.0_f64; 6];
    drr.copy_from_slice(&dr[..6]);
    let mut number = 0usize;
    let mut nr = [0usize; 6];
    let mut delta = [0.0_f64; 6];
    if id0 <= 0 {
        number = 1;
        nr[0] = 1;
        delta[0] = step[0];
    }
    if !(iop0 == 0 || ider[1] != 0) {
        let step2 = step[0] * 3.0 / (tu[4] - tu[3]);
        nr[number] = 2;
        nr[number + 1] = 3;
        delta[number] = step2;
        delta[number + 1] = step2;
        number += 2;
    }
    if id1 <= 0 {
        number += 1;
        nr[number - 1] = 4;
        delta[number - 1] = step[1];
    }
    if !(iop1 == 0 || ider[3] != 0) {
        let step2 = step[1] * 3.0 / (tu[nu - 1] - tu[nu - 5]);
        nr[number] = 5;
        nr[number + 1] = 6;
        delta[number] = step2;
        delta[number + 1] = step2;
        number += 2;
    }
    if number == 0 {
        return;
    }
    let mut sum = [0.0_f64; 6];
    let mut a = [0.0_f64; 36];
    let mut gg = [0.0_f64; 6];
    let mut skip = false;
    for i in 1..=number {
        let l = nr[i - 1];
        let step1 = delta[i - 1];
        drr[l - 1] = dr[l - 1] + step1;
        let mut sm = fpgrsp(g, true, &drr, iop0, iop1, tu, nu, tv, nv, p, c, res);
        if id0 == 0 {
            sq0 = (r0 - drr[0]) * (r0 - drr[0]);
        }
        if id1 == 0 {
            sq1 = (r1 - drr[3]) * (r1 - drr[3]);
        }
        sm = sm + sq0 + sq1;
        sum[i - 1] = sm;
        drr[l - 1] = dr[l - 1] - step1;
        let mut sqq = fpgrsp(g, true, &drr, iop0, iop1, tu, nu, tv, nv, p, c, res);
        if id0 == 0 {
            sq0 = (r0 - drr[0]) * (r0 - drr[0]);
        }
        if id1 == 0 {
            sq1 = (r1 - drr[3]) * (r1 - drr[3]);
        }
        sqq = sqq + sq0 + sq1;
        drr[l - 1] = dr[l - 1];
        a[(i - 1) + (i - 1) * 6] = (sum[i - 1] + sqq - sq - sq) / (step1 * step1);
        if a[(i - 1) + (i - 1) * 6] <= 0.0 {
            skip = true;
            break;
        }
        gg[i - 1] = (sqq - sum[i - 1]) / (step1 + step1);
    }
    if !skip {
        if number != 1 {
            for i in 2..=number {
                let l1 = nr[i - 1];
                let step1 = delta[i - 1];
                drr[l1 - 1] = dr[l1 - 1] + step1;
                for j in 1..i {
                    let l2 = nr[j - 1];
                    let step2 = delta[j - 1];
                    drr[l2 - 1] = dr[l2 - 1] + step2;
                    let mut sqq = fpgrsp(g, true, &drr, iop0, iop1, tu, nu, tv, nv, p, c, res);
                    if id0 == 0 {
                        sq0 = (r0 - drr[0]) * (r0 - drr[0]);
                    }
                    if id1 == 0 {
                        sq1 = (r1 - drr[3]) * (r1 - drr[3]);
                    }
                    sqq = sqq + sq0 + sq1;
                    a[(i - 1) + (j - 1) * 6] =
                        (sq + sqq - sum[i - 1] - sum[j - 1]) / (step1 * step2);
                    drr[l2 - 1] = dr[l2 - 1];
                }
                drr[l1 - 1] = dr[l1 - 1];
            }
        }
        fpsysy(&mut a, number, &mut gg);
        for i in 1..=number {
            let l = nr[i - 1];
            dr[l - 1] += gg[i - 1];
        }
    }
    let _ = fpgrsp(g, false, dr, iop0, iop1, tu, nu, tv, nv, p, c, res);
}

/// The outcome of `spgrid`.
#[derive(Clone, Debug)]
pub(crate) struct SpgridOutput {
    pub tu: Vec<f64>,
    pub tv: Vec<f64>,
    pub c: Vec<f64>,
    pub fp: f64,
    pub ier: i32,
}

/// `spgrid` with `iopt[0] = 0` (the only mode SciPy uses): the spline on the sphere for the grid data `r`
/// (`mu` rows in `u`, `mv` columns in `v`).
pub(crate) fn spgrid(
    iopt: [i32; 3],
    ider: [i32; 4],
    u: &[f64],
    v: &[f64],
    r: &[f64],
    r0: f64,
    r1: f64,
    s: f64,
    nuest: usize,
    nvest: usize,
) -> SpgridOutput {
    let mu = u.len();
    let mv = v.len();
    let m = mu * mv;
    let mut out = SpgridOutput {
        tu: Vec::new(),
        tv: Vec::new(),
        c: Vec::new(),
        fp: 0.0,
        ier: 10,
    };
    let per = PI + PI;
    let ve = v[0] + per;
    let maxit = 20;
    let tol = 1e-3;
    let io = |i: usize| iopt[i];
    if io(0) != 0 || !(0..=1).contains(&io(1)) || !(0..=1).contains(&io(2)) {
        return out;
    }
    if !(-1..=1).contains(&ider[0]) || !(0..=1).contains(&ider[1]) || (ider[1] == 1 && io(1) == 0) {
        return out;
    }
    if !(-1..=1).contains(&ider[2]) || !(0..=1).contains(&ider[3]) || (ider[3] == 1 && io(2) == 0) {
        return out;
    }
    let mut mumin = 4i64;
    if ider[0] >= 0 {
        mumin -= 1;
    }
    if io(1) == 1 && ider[1] == 1 {
        mumin -= 1;
    }
    if ider[2] >= 0 {
        mumin -= 1;
    }
    if io(2) == 1 && ider[3] == 1 {
        mumin -= 1;
    }
    if mumin == 0 {
        mumin = 1;
    }
    if (mu as i64) < mumin || mv < 4 || nuest < 8 || nvest < 8 {
        return out;
    }
    if u[0] <= 0.0 || u[mu - 1] >= PI {
        return out;
    }
    for i in 1..mu {
        if u[i - 1] >= u[i] {
            return out;
        }
    }
    if v[0] < -PI || v[0] >= PI || v[mv - 1] >= v[0] + per {
        return out;
    }
    for i in 1..mv {
        if v[i - 1] >= v[i] {
            return out;
        }
    }
    let iop1 = io(1) as usize;
    let iop2 = io(2) as usize;
    let cond1 = s < 0.0;
    let cond2 = (s == 0.0 && nuest < mu + 6 + iop1 + iop2) || nvest < mv + 7;
    if cond1 || cond2 {
        return out;
    }
    let rn = mv as f64;
    let rb = if ider[0] >= 0 {
        r0
    } else {
        let mut rb = 0.0;
        for i in 1..=mv {
            rb += r[i - 1];
        }
        rb / rn
    };
    let re = if ider[2] >= 0 {
        r1
    } else {
        let mut re = 0.0;
        let mut j = m;
        for _ in 1..=mv {
            re += r[j - 1];
            j -= 1;
        }
        re / rn
    };
    let (mut rmin, mut rmax) = (rb, re);
    for i in 0..m {
        if r[i] < rmin {
            rmin = r[i];
        }
        if r[i] > rmax {
            rmax = r[i];
        }
    }
    let mut dr = [rb, 0.0, 0.0, re, 0.0, 0.0];
    let mut step = [rmax - rmin, rmax - rmin];
    let mut lastu0 = mu;
    let mut lastu1 = mu;

    // ---- fpspgr ----
    let nc = (nuest - 4) * (nvest - 4);
    let mut tu = vec![0.0_f64; nuest + 2];
    let mut tv = vec![0.0_f64; nvest + 2];
    let mut c = vec![0.0_f64; nc.max(1) + 8];
    let mm = nuest.max(mv + nvest);
    let mvnu = nuest * (mv + nvest - 8);
    let mut gr = Gr {
        u,
        mu,
        v,
        mv,
        r,
        spu: vec![0.0; 4 * mu],
        spv: vec![0.0; 4 * mv],
        right: vec![0.0; mm + 8],
        q: vec![0.0; mvnu.max(nc) + 8],
        au: vec![0.0; 5 * nuest + 8],
        av1: vec![0.0; 6 * nvest + 8],
        av2: vec![0.0; 4 * nvest + 8],
        bu: vec![0.0; 5 * nuest + 8],
        bv: vec![0.0; 5 * nvest + 8],
        a0: vec![0.0; 2 * mv + 4],
        a1: vec![0.0; 2 * mv + 4],
        b0: vec![0.0; 2 * nvest + 4],
        b1: vec![0.0; 2 * nvest + 4],
        c0: vec![0.0; nvest + 4],
        c1: vec![0.0; nvest + 4],
        cosi: vec![0.0; 2 * nvest + 4],
        nru: vec![0; mu + 1],
        nrv: vec![0; mv + 1],
    };
    let mut res = Resid {
        fp: 0.0,
        fpu: vec![0.0; nuest + 2],
        fpv: vec![0.0; nvest + 2],
    };
    let mut ier = 0i32;
    let mut nu;
    let mut nv;
    let mut fp0 = 0.0_f64;
    let mut fpold = 0.0_f64;
    let mut reducu = 0.0_f64;
    let mut reducv = 0.0_f64;
    let mut nplusu = 0usize;
    let mut nplusv = 0usize;
    let mut lastdi: i32 = 0;
    let mut nrdatu = vec![0usize; nuest + 2];
    let mut nrdatv = vec![0usize; nvest + 2];
    let mut idd = [0i32; 4];
    let mut p = -1.0_f64;
    let vb = v[0];
    let acc = tol * s;
    let numax = mu + 6 + iop1 + iop2;
    let nvmax = mv + 7;
    let nue = numax.min(nuest);
    let nve = nvmax.min(nvest);
    let mut fp;
    let mut fpms = 0.0_f64;

    'done: {
        if s <= 0.0 || s.is_nan() {
            // spline interpolation
            nu = numax;
            nv = nvmax;
            if nu > nuest || nv > nvest {
                ier = 1;
                fp = 0.0;
                break 'done;
            }
            for l in 1..=mv {
                tv[l + 2] = v[l - 1];
            }
            tv[mv + 3] = ve;
            let mut l1 = mv - 2;
            let mut l2 = mv + 5;
            for i in 1..=3 {
                tv[i - 1] = v[l1 - 1] - per;
                tv[l2 - 1] = v[i] + per;
                l1 += 1;
                l2 += 1;
            }
            idd[0] = ider[0];
            if idd[0] == 0 {
                idd[0] = 1;
            }
            if idd[0] > 0 {
                dr[0] = rb;
            }
            idd[1] = ider[1];
            idd[2] = ider[2];
            if idd[2] == 0 {
                idd[2] = 1;
            }
            if idd[2] > 0 {
                dr[3] = re;
            }
            idd[3] = ider[3];
            let c1 = ider[0] < 0 || ider[2] < 0;
            let c2 = io(1) != 0 && ider[1] == 0;
            let c3 = io(2) == 0 || ider[3] != 0;
            if c1 || c2 || !c3 {
                let mut i1 = 3usize;
                let i2 = mu as i64 - 2;
                nu = 4;
                for _ in 1..=mu {
                    if i1 as i64 > i2 {
                        break;
                    }
                    nu += 1;
                    tu[nu - 1] = u[i1 - 1];
                    i1 += 2;
                }
                for i in 1..=4 {
                    tu[i - 1] = 0.0;
                    nu += 1;
                    tu[nu - 1] = PI;
                }
                fpopsp(
                    &mut gr, rb, re, &mut dr, &iopt, &idd, &tu, nu, &tv, nv, p, &step, &mut c,
                    &mut res,
                );
            }
            let nn = numax - 8;
            if nn != 0 {
                let mut ju = 2 - iop1;
                for l in 1..=nn {
                    tu[l + 3] = u[ju - 1];
                    ju += 1;
                }
                nu = numax;
                let mut l = nu;
                for i in 1..=4 {
                    tu[i - 1] = 0.0;
                    tu[l - 1] = PI;
                    l -= 1;
                }
            }
            fpopsp(
                &mut gr, rb, re, &mut dr, &iopt, &idd, &tu, nu, &tv, nv, p, &step, &mut c, &mut res,
            );
            ier = -1;
            fp = 0.0;
            break 'done;
        }

        // s > 0 with iopt[0] = 0: start with the least-squares polynomial
        ier = -2;
        idd = [ider[0], 1, ider[2], 1];
        nu = 8;
        nv = 8;
        nrdatu[0] = mu - 2 + iop1 + iop2;
        nrdatv[0] = mv - 1;
        lastdi = 0;
        nplusu = 0;
        nplusv = 0;
        fp0 = 0.0;
        fpold = 0.0;
        reducu = 0.0;
        reducv = 0.0;
        let mut fpintu = vec![0.0_f64; nuest + 2];
        let mut fpintv = vec![0.0_f64; nvest + 2];
        let mut nplu = 0usize;
        let mut nplv = 0usize;
        let mpm = mu + mv;
        fp = 0.0;
        let mut nrintu = 0usize;
        let mut nrintv = 0usize;
        for _iter in 1..=mpm {
            nrintu = nu - 7;
            nrintv = nv - 7;
            let mut i = nu;
            for j in 1..=4 {
                tu[j - 1] = 0.0;
                tu[i - 1] = PI;
                i -= 1;
            }
            let mut l1 = 4usize;
            let mut l2 = l1;
            let mut l3 = nv - 3;
            let mut l4 = l3;
            tv[l2 - 1] = vb;
            tv[l3 - 1] = ve;
            for _ in 1..=3 {
                l1 += 1;
                l2 -= 1;
                l3 += 1;
                l4 -= 1;
                tv[l2 - 1] = tv[l4 - 1] - per;
                tv[l3 - 1] = tv[l1 - 1] + per;
            }
            let mut ktu = nrdatu[0] + 2 - iop1;
            if (ktu as i64) < mumin {
                ktu = mumin as usize;
            }
            if ktu != lastu0 {
                let mut rmin = rb;
                let mut rmax = rb;
                // FITPACK reads up to one grid row past the end of `r` here when the south pole is continuous
                // (undefined behaviour in the original); only the data are used
                let l = (mv * ktu).min(m);
                for i in 1..=l {
                    if r[i - 1] < rmin {
                        rmin = r[i - 1];
                    }
                    if r[i - 1] > rmax {
                        rmax = r[i - 1];
                    }
                }
                step[0] = rmax - rmin;
                lastu0 = ktu;
            }
            ktu = nrdatu[nrintu - 1] + 2 - iop2;
            if (ktu as i64) < mumin {
                ktu = mumin as usize;
            }
            if ktu != lastu1 {
                let mut rmin = re;
                let mut rmax = re;
                let l = (mv * ktu).min(m);
                let mut j = m;
                for _ in 1..=l {
                    if r[j - 1] < rmin {
                        rmin = r[j - 1];
                    }
                    if r[j - 1] > rmax {
                        rmax = r[j - 1];
                    }
                    j -= 1;
                }
                step[1] = rmax - rmin;
                lastu1 = ktu;
            }
            fpopsp(
                &mut gr, rb, re, &mut dr, &iopt, &idd, &tu, nu, &tv, nv, p, &step, &mut c, &mut res,
            );
            fp = res.fp;
            fpintu[..nu].copy_from_slice(&res.fpu[..nu]);
            fpintv[..nv].copy_from_slice(&res.fpv[..nv]);
            if step[0] < 0.0 {
                step[0] = -step[0];
            }
            if step[1] < 0.0 {
                step[1] = -step[1];
            }
            if ier == -2 {
                fp0 = fp;
            }
            fpms = fp - s;
            if fpms.abs() < acc {
                break 'done;
            }
            if fpms < 0.0 {
                break;
            }
            if nu == numax && nv == nvmax {
                ier = -1;
                fp = 0.0;
                break 'done;
            }
            if nu == nue && nv == nve {
                ier = 1;
                break 'done;
            }
            if ider[0] == 0 {
                fpintu[0] += (rb - dr[0]) * (rb - dr[0]);
            }
            if ider[2] == 0 {
                fpintu[nrintu - 1] += (re - dr[3]) * (re - dr[3]);
            }
            ier = 0;

            let mut target;
            if lastdi == 0 {
                nplv = 3;
                idd[1] = ider[1];
                idd[3] = ider[3];
                fpold = fp;
                target = 230;
            } else {
                if lastdi < 0 {
                    reducu = fpold - fp;
                } else {
                    reducv = fpold - fp;
                }
                fpold = fp;
                nplu = 1;
                if nu != 8 {
                    let mut npl1 = nplusu * 2;
                    let rn = nplusu as f64;
                    if reducu > acc {
                        let val = rn * fpms / reducu;
                        npl1 = if val > f64::from(i32::MAX) {
                            i32::MAX as usize
                        } else {
                            val as usize
                        };
                    }
                    let max1 = npl1.max(nplusu / 2);
                    let max2 = max1.max(1);
                    nplu = (nplusu * 2).min(max2);
                }
                nplv = 3;
                if nv != 8 {
                    let mut npl1 = nplusv * 2;
                    let rn = nplusv as f64;
                    if reducv > acc {
                        let val = rn * fpms / reducv;
                        npl1 = if val > f64::from(i32::MAX) {
                            i32::MAX as usize
                        } else {
                            val as usize
                        };
                    }
                    let max1 = npl1.max(nplusv / 2);
                    let max2 = max1.max(1);
                    nplv = (nplusv * 2).min(max2);
                }
                target = if nplu > nplv {
                    230
                } else if nplu < nplv || lastdi <= 0 {
                    210
                } else {
                    230
                };
            }
            loop {
                if target == 210 {
                    if nu == nue {
                        target = 230;
                        continue;
                    }
                    lastdi = -1;
                    nplusu = nplu;
                    let istart = usize::from(iopt[1] == 0);
                    for _ in 1..=nplusu {
                        fpknot(
                            u,
                            &mut tu,
                            &mut nu,
                            &mut fpintu,
                            &mut nrdatu,
                            &mut nrintu,
                            istart,
                        );
                        if nu == nue {
                            break;
                        }
                    }
                    break;
                }
                // 230
                if nv == nve {
                    target = 210;
                    continue;
                }
                lastdi = 1;
                nplusv = nplv;
                for _ in 1..=nplusv {
                    fpknot(
                        v,
                        &mut tv,
                        &mut nv,
                        &mut fpintv,
                        &mut nrdatv,
                        &mut nrintv,
                        1,
                    );
                    if nv == nve {
                        break;
                    }
                }
                break;
            }
        }
        if ier == -2 {
            break 'done;
        }

        // part 2: the smoothing spline
        let mut p1 = 0.0_f64;
        let mut f1 = fp0 - s;
        let mut p3 = -1.0_f64;
        let mut f3 = fpms;
        p = 1.0;
        let mut drr = dr;
        let mut ich1 = 0;
        let mut ich3 = 0;
        for iter in 1..=maxit {
            fpopsp(
                &mut gr, rb, re, &mut drr, &iopt, &idd, &tu, nu, &tv, nv, p, &step, &mut c,
                &mut res,
            );
            fp = res.fp;
            fpms = fp - s;
            if fpms.abs() < acc {
                break 'done;
            }
            if iter == maxit {
                ier = 3;
                break 'done;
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
                break 'done;
            }
            p = fprati(&mut p1, &mut f1, p2, f2, &mut p3, &mut f3);
        }
    }
    out.tu = tu[..nu].to_vec();
    out.tv = tv[..nv].to_vec();
    out.c = c[..(nu - 4) * (nv - 4)].to_vec();
    out.fp = fp;
    out.ier = ier;
    out
}

/// `scipy.interpolate.RectSphereBivariateSpline`: a smoothing (or interpolating) cubic spline on the sphere for data
/// given on a rectangular grid of colatitudes `u` and longitudes `v`.
#[derive(Clone, Debug, PartialEq)]
pub struct RectSphereBivariateSpline {
    tu: Vec<f64>,
    tv: Vec<f64>,
    c: Vec<f64>,
    fp: f64,
}

/// The pole conditions and smoothing factor of [`RectSphereBivariateSpline::new`] (`s = 0`, no conditions by default).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RectSphereOptions {
    /// Smoothing factor (`0` interpolates).
    pub s: f64,
    /// Continuity of the derivative at the north and south pole.
    pub pole_continuity: (bool, bool),
    /// Values of the surface at the two poles (`None` to estimate them).
    pub pole_values: (Option<f64>, Option<f64>),
    /// Whether the given pole values are exact.
    pub pole_exact: (bool, bool),
    /// Whether the surface is flat (zero derivatives) at the poles.
    pub pole_flat: (bool, bool),
}

impl RectSphereBivariateSpline {
    /// `RectSphereBivariateSpline(u, v, r, s=s, pole_continuity=..., pole_values=..., pole_exact=..., pole_flat=...)`
    /// for the values `r` (row-major, `u.len()` rows and `v.len()` columns).
    ///
    /// # Errors
    /// `ValueError` for unordered or out-of-range grids, mismatched shapes, inconsistent pole options, negative `s`
    /// or a FITPACK failure (`ier` not in `{0, -1, -2}`).
    pub fn new(u: &[f64], v: &[f64], r: &[f64], opts: &RectSphereOptions) -> Result<Self> {
        if u.is_empty() || v.is_empty() {
            return Err(value_error("u and v must not be empty"));
        }
        let (r0, r1) = opts.pole_values;
        let mut iopt = [
            0i32,
            i32::from(opts.pole_continuity.0),
            i32::from(opts.pole_continuity.1),
        ];
        let mut ider = [-1i32, 0, -1, 0];
        if r0.is_some() {
            ider[0] = i32::from(opts.pole_exact.0);
        }
        if r1.is_some() {
            ider[2] = i32::from(opts.pole_exact.1);
        }
        ider[1] = i32::from(opts.pole_flat.0);
        ider[3] = i32::from(opts.pole_flat.1);
        if !(0.0 < u[0] && u[u.len() - 1] < PI) {
            return Err(value_error("u should be between (0, pi)"));
        }
        if !(-PI <= v[0] && v[0] < PI) {
            return Err(value_error("v[0] should be between [-pi, pi)"));
        }
        if v[v.len() - 1].is_nan() || v[v.len() - 1] > v[0] + 2.0 * PI {
            return Err(value_error("v[-1] should be v[0] + 2pi or less "));
        }
        if !u.windows(2).all(|w| w[1] - w[0] > 0.0) {
            return Err(value_error("u must be strictly increasing"));
        }
        if !v.windows(2).all(|w| w[1] - w[0] > 0.0) {
            return Err(value_error("v must be strictly increasing"));
        }
        if r.len() != u.len() * v.len() {
            return Err(value_error("r must have u.len() rows and v.len() columns"));
        }
        if (!opts.pole_continuity.1 && opts.pole_flat.1)
            || (!opts.pole_continuity.0 && opts.pole_flat.0)
        {
            return Err(value_error(
                "if pole_continuity is False, so must be pole_flat",
            ));
        }
        if opts.s.is_nan() || opts.s < 0.0 {
            return Err(value_error("s should be positive"));
        }
        let (mu, mv) = (u.len(), v.len());
        let (nuest, nvest) = if opts.s == 0.0 {
            (mu + 6 + iopt[1] as usize + iopt[2] as usize, mv + 7)
        } else {
            (
                (mu + 6 + iopt[1] as usize + iopt[2] as usize)
                    .max(8 + ((mu as f64) / 2.0).sqrt() as usize),
                (mv + 7).max(8 + ((mv as f64) / 2.0).sqrt() as usize),
            )
        };
        iopt[0] = 0;
        let out = spgrid(
            iopt,
            ider,
            u,
            v,
            r,
            r0.unwrap_or(0.0),
            r1.unwrap_or(0.0),
            opts.s,
            nuest,
            nvest,
        );
        if out.ier == 10 {
            return Err(value_error("Invalid input parameters to spgrid"));
        }
        if ![0, -1, -2].contains(&out.ier) {
            return Err(value_error(format!(
                "the spherical spline fit failed (ier = {})",
                out.ier
            )));
        }
        Ok(Self {
            tu: out.tu,
            tv: out.tv,
            c: out.c,
            fp: out.fp,
        })
    }

    /// The knots in `u` and `v` (`get_knots`).
    #[must_use]
    pub fn get_knots(&self) -> (Vec<f64>, Vec<f64>) {
        (self.tu.clone(), self.tv.clone())
    }

    /// The coefficients (`get_coeffs`).
    #[must_use]
    pub fn get_coeffs(&self) -> Vec<f64> {
        self.c.clone()
    }

    /// The sum of squared residuals (`get_residual`).
    #[must_use]
    pub fn get_residual(&self) -> f64 {
        self.fp
    }

    /// The spline (or its `dtheta`, `dphi` partial derivative) at a point (`ev`).
    ///
    /// # Errors
    /// `ValueError` for `theta` outside `[0, pi]` or derivative orders above 2.
    pub fn ev(&self, theta: f64, phi: f64, dtheta: usize, dphi: usize) -> Result<f64> {
        if !(0.0..=PI).contains(&theta) {
            return Err(value_error("requested theta out of bounds."));
        }
        bisplev(theta, phi, &self.tu, &self.tv, &self.c, 3, 3, dtheta, dphi)
    }
}
