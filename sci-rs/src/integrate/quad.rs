//! Adaptive quadrature: a port of QUADPACK's `qags` and `qagi` (Gauss-Kronrod 21-point and 15-point rules with the epsilon
//! algorithm), the routines behind `scipy.integrate.quad`, and `dblquad`, `tplquad`, `nquad` built on it.

use super::gk_nodes::{WG15, WG21, WGK15, WGK21, XGK15, XGK21};

const EPMACH: f64 = f64::EPSILON;
const UFLOW: f64 = f64::MIN_POSITIVE;
const OFLOW: f64 = f64::MAX;

/// The outcome of [`quad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadResult {
    /// The estimate of the integral.
    pub value: f64,
    /// An estimate of the absolute error.
    pub abserr: f64,
    /// The number of integrand evaluations.
    pub neval: usize,
    /// QUADPACK's status: 0 for success, 1 maximum number of subdivisions, 2 roundoff, 3 bad integrand behaviour, 4 no convergence
    /// in the extrapolation, 5 probably divergent, 6 invalid input.
    pub ier: u8,
}

/// One application of a Gauss-Kronrod rule: (result, abserr, resabs, resasc).
type Rule<'a> = &'a mut dyn FnMut(f64, f64) -> (f64, f64, f64, f64);

fn finish(
    result: f64,
    resk: f64,
    resg: f64,
    hl: f64,
    resabs: f64,
    resasc: f64,
) -> (f64, f64, f64, f64) {
    let mut abserr = ((resk - resg) * hl).abs();
    if resasc != 0.0 && abserr != 0.0 {
        abserr = resasc * (1.0_f64).min((200.0 * abserr / resasc).powf(1.5));
    }
    if resabs > UFLOW / (50.0 * EPMACH) {
        abserr = abserr.max(EPMACH * 50.0 * resabs);
    }
    (result, abserr, resabs, resasc)
}

/// QUADPACK `qk21` on `[a, b]`.
fn qk21(f: &mut dyn FnMut(f64) -> f64, a: f64, b: f64, count: &mut usize) -> (f64, f64, f64, f64) {
    let centr = 0.5 * (a + b);
    let hl = 0.5 * (b - a);
    let dhl = hl.abs();
    let fc = f(centr);
    let mut resg = 0.0;
    let mut resk = WGK21[10] * fc;
    let mut resabs = resk.abs();
    let mut fv1 = [0.0; 10];
    let mut fv2 = [0.0; 10];
    for j in 0..5 {
        let jtw = 2 * j + 1;
        let absc = hl * XGK21[jtw];
        let (f1, f2) = (f(centr - absc), f(centr + absc));
        fv1[jtw] = f1;
        fv2[jtw] = f2;
        let fsum = f1 + f2;
        resg += WG21[jtw] * fsum;
        resk += WGK21[jtw] * fsum;
        resabs += WGK21[jtw] * (f1.abs() + f2.abs());
    }
    for j in 0..5 {
        let jtwm1 = 2 * j;
        let absc = hl * XGK21[jtwm1];
        let (f1, f2) = (f(centr - absc), f(centr + absc));
        fv1[jtwm1] = f1;
        fv2[jtwm1] = f2;
        resk += WGK21[jtwm1] * (f1 + f2);
        resabs += WGK21[jtwm1] * (f1.abs() + f2.abs());
    }
    *count += 43;
    let reskh = resk * 0.5;
    let mut resasc = WGK21[10] * (fc - reskh).abs();
    for j in 0..10 {
        resasc += WGK21[j] * ((fv1[j] - reskh).abs() + (fv2[j] - reskh).abs());
    }
    finish(resk * hl, resk, resg, hl, resabs * dhl, resasc * dhl)
}

/// QUADPACK `qk15i`: the 15-point rule on `[a, b]` within `(0, 1]` for the transformed infinite range.
fn qk15i(
    f: &mut dyn FnMut(f64) -> f64,
    boun: f64,
    inf: i32,
    a: f64,
    b: f64,
    count: &mut usize,
) -> (f64, f64, f64, f64) {
    let dinf = f64::from(inf.min(1));
    let centr = 0.5 * (a + b);
    let hl = 0.5 * (b - a);
    let mut eval = |t: f64| -> f64 {
        let x = boun + dinf * (1.0 - t) / t;
        let mut v = f(x);
        if inf == 2 {
            v += f(-x);
        }
        (v / t) / t
    };
    let fc = eval(centr);
    let mut resg = WG15[7] * fc;
    let mut resk = WGK15[7] * fc;
    let mut resabs = resk.abs();
    let mut fv1 = [0.0; 7];
    let mut fv2 = [0.0; 7];
    for j in 0..7 {
        let absc = hl * XGK15[j];
        let (f1, f2) = (eval(centr - absc), eval(centr + absc));
        fv1[j] = f1;
        fv2[j] = f2;
        let fsum = f1 + f2;
        resg += WG15[j] * fsum;
        resk += WGK15[j] * fsum;
        resabs += WGK15[j] * (f1.abs() + f2.abs());
    }
    *count += if inf == 2 { 30 } else { 15 };
    let reskh = resk * 0.5;
    let mut resasc = WGK15[7] * (fc - reskh).abs();
    for j in 0..7 {
        resasc += WGK15[j] * ((fv1[j] - reskh).abs() + (fv2[j] - reskh).abs());
    }
    finish(resk * hl, resk, resg, hl, resabs * hl, resasc * hl)
}

/// QUADPACK `qelg`: the epsilon algorithm. Arrays are one-based (index 0 unused), as in the Fortran.
fn qelg(
    n: &mut usize,
    epstab: &mut [f64; 53],
    res3la: &mut [f64; 4],
    nres: &mut usize,
) -> (f64, f64) {
    *nres += 1;
    let mut abserr = OFLOW;
    let mut result = epstab[*n];
    if *n < 3 {
        return (result, abserr.max(5.0 * EPMACH * result.abs()));
    }
    let limexp = 50;
    epstab[*n + 2] = epstab[*n];
    let newelm = (*n - 1) / 2;
    epstab[*n] = OFLOW;
    let num = *n;
    let mut k1 = *n;
    for i in 1..=newelm {
        let k2 = k1 - 1;
        let k3 = k1 - 2;
        let mut res = epstab[k1 + 2];
        let e0 = epstab[k3];
        let e1 = epstab[k2];
        let e2 = res;
        let e1abs = e1.abs();
        let delta2 = e2 - e1;
        let err2 = delta2.abs();
        let tol2 = e2.abs().max(e1abs) * EPMACH;
        let delta3 = e1 - e0;
        let err3 = delta3.abs();
        let tol3 = e1abs.max(e0.abs()) * EPMACH;
        if err2 <= tol2 && err3 <= tol3 {
            result = res;
            abserr = err2 + err3;
            return (result, abserr.max(5.0 * EPMACH * result.abs()));
        }
        let e3 = epstab[k1];
        epstab[k1] = e1;
        let delta1 = e1 - e3;
        let err1 = delta1.abs();
        let tol1 = e1abs.max(e3.abs()) * EPMACH;
        if err1 <= tol1 || err2 <= tol2 || err3 <= tol3 {
            *n = i + i - 1;
            break;
        }
        let ss = 1.0 / delta1 + 1.0 / delta2 - 1.0 / delta3;
        let epsinf = (ss * e1).abs();
        if epsinf <= 1e-4 {
            *n = i + i - 1;
            break;
        }
        res = e1 + 1.0 / ss;
        epstab[k1] = res;
        k1 -= 2;
        let error = err2 + (res - e2).abs() + err3;
        if error <= abserr {
            abserr = error;
            result = res;
        }
    }
    if *n == limexp {
        *n = 2 * (limexp / 2) - 1;
    }
    let mut ib = if num.is_multiple_of(2) { 2 } else { 1 };
    let ie = newelm + 1;
    for _ in 1..=ie {
        let ib2 = ib + 2;
        epstab[ib] = epstab[ib2];
        ib = ib2;
    }
    if num != *n {
        let indx = num - *n + 1;
        for i in 1..=*n {
            epstab[i] = epstab[indx + i - 1];
        }
    }
    if *nres < 4 {
        res3la[*nres] = result;
        abserr = OFLOW;
    } else {
        abserr =
            (result - res3la[3]).abs() + (result - res3la[2]).abs() + (result - res3la[1]).abs();
        res3la[1] = res3la[2];
        res3la[2] = res3la[3];
        res3la[3] = result;
    }
    (result, abserr.max(5.0 * EPMACH * result.abs()))
}

/// QUADPACK `qpsrt`: keeps the list of interval errors in descending order. One-based arrays.
fn qpsrt(
    limit: usize,
    last: usize,
    maxerr: &mut usize,
    ermax: &mut f64,
    elist: &[f64],
    iord: &mut [usize],
    nrmax: &mut usize,
) {
    if last <= 2 {
        iord[1] = 1;
        iord[2] = 2;
    } else {
        let errmax = elist[*maxerr];
        if *nrmax != 1 {
            let ido = *nrmax - 1;
            for _ in 1..=ido {
                let isucc = iord[*nrmax - 1];
                if errmax <= elist[isucc] {
                    break;
                }
                iord[*nrmax] = isucc;
                *nrmax -= 1;
            }
        }
        let jupbn = if last > limit / 2 + 2 {
            limit + 3 - last
        } else {
            last
        };
        let errmin = elist[last];
        let jbnd = jupbn - 1;
        let ibeg = *nrmax + 1;
        let mut placed = false;
        let mut i = ibeg;
        while i <= jbnd {
            let isucc = iord[i];
            if errmax >= elist[isucc] {
                // insert errmax at i-1, then errmin
                iord[i - 1] = *maxerr;
                let mut k = jbnd;
                let mut done = false;
                for _ in i..=jbnd {
                    let isucc = iord[k];
                    if errmin < elist[isucc] {
                        iord[k + 1] = last;
                        done = true;
                        break;
                    }
                    iord[k + 1] = isucc;
                    k -= 1;
                }
                if !done {
                    iord[i] = last;
                }
                placed = true;
                break;
            }
            iord[i - 1] = isucc;
            i += 1;
        }
        if !placed {
            iord[jbnd] = *maxerr;
            iord[jupbn] = last;
        }
    }
    *maxerr = iord[*nrmax];
    *ermax = elist[*maxerr];
}

/// QUADPACK `qagse`/`qagie` over `[a, b]` with the rule `rule`.
fn adapt(
    rule: Rule<'_>,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
    neval: &mut usize,
) -> (f64, f64, u8) {
    let limit = limit.max(1);
    let mut alist = vec![0.0; limit + 2];
    let mut blist = vec![0.0; limit + 2];
    let mut rlist = vec![0.0; limit + 2];
    let mut elist = vec![0.0; limit + 2];
    let mut iord = vec![0usize; limit + 2];
    let mut rlist2 = [0.0f64; 53];
    let mut res3la = [0.0f64; 4];
    alist[1] = a;
    blist[1] = b;
    let (mut result, mut abserr, defabs, resabs) = rule(a, b);
    *neval += 1;
    let dres = result.abs();
    let mut errbnd = epsabs.max(epsrel * dres);
    let mut ier = 0u8;
    if abserr <= 100.0 * EPMACH * defabs && abserr > errbnd {
        ier = 2;
    }
    if limit == 1 {
        ier = 1;
    }
    if ier != 0 || (abserr <= errbnd && abserr != resabs) || abserr == 0.0 {
        return (result, abserr, ier);
    }
    rlist2[1] = result;
    let mut errmax = abserr;
    let mut maxerr = 1usize;
    rlist[1] = result;
    elist[1] = abserr;
    let mut area = result;
    let mut errsum = abserr;
    abserr = OFLOW;
    let mut nrmax = 1usize;
    let mut nres = 0usize;
    let mut numrl2 = 2usize;
    let mut ktmin = 0;
    let mut extrap = false;
    let mut noext = false;
    let mut ierro = 0u8;
    let (mut iroff1, mut iroff2, mut iroff3) = (0, 0, 0);
    let ksgn = if dres >= (1.0 - 50.0 * EPMACH) * defabs {
        1
    } else {
        -1
    };
    let mut small = 0.0;
    let mut erlarg = 0.0;
    let mut ertest = 0.0;
    let mut correc = 0.0;
    let mut last = 1usize;
    let mut converged_sum = false;
    let mut fell_through = true;
    iord[1] = 1;
    for l in 2..=limit {
        last = l;
        let a1 = alist[maxerr];
        let b1 = 0.5 * (alist[maxerr] + blist[maxerr]);
        let a2 = b1;
        let b2 = blist[maxerr];
        let erlast = errmax;
        let (area1, error1, _, defab1) = rule(a1, b1);
        let (area2, error2, _, defab2) = rule(a2, b2);
        *neval += 2;
        let area12 = area1 + area2;
        let erro12 = error1 + error2;
        errsum = errsum + erro12 - errmax;
        area = area + area12 - rlist[maxerr];
        if defab1 != error1 && defab2 != error2 {
            if (rlist[maxerr] - area12).abs() <= 1e-5 * area12.abs() && erro12 >= 0.99 * errmax {
                if extrap {
                    iroff2 += 1;
                } else {
                    iroff1 += 1;
                }
            }
            if last > 10 && erro12 > errmax {
                iroff3 += 1;
            }
        }
        rlist[maxerr] = area1;
        rlist[last] = area2;
        errbnd = epsabs.max(epsrel * area.abs());
        if iroff1 + iroff2 >= 10 || iroff3 >= 20 {
            ier = 2;
        }
        if iroff2 >= 5 {
            ierro = 3;
        }
        if last == limit {
            ier = 1;
        }
        if a1.abs().max(b2.abs()) <= (1.0 + 100.0 * EPMACH) * (a2.abs() + 1000.0 * UFLOW) {
            ier = 4;
        }
        if error2 > error1 {
            alist[maxerr] = a2;
            alist[last] = a1;
            blist[last] = b1;
            rlist[maxerr] = area2;
            rlist[last] = area1;
            elist[maxerr] = error2;
            elist[last] = error1;
        } else {
            alist[last] = a2;
            blist[maxerr] = b1;
            blist[last] = b2;
            elist[maxerr] = error1;
            elist[last] = error2;
        }
        qpsrt(
            limit,
            last,
            &mut maxerr,
            &mut errmax,
            &elist,
            &mut iord,
            &mut nrmax,
        );
        if errsum <= errbnd {
            converged_sum = true;
            fell_through = false;
            break;
        }
        if ier != 0 {
            fell_through = false;
            break;
        }
        if last == 2 {
            small = (b - a).abs() * 0.375;
            erlarg = errsum;
            ertest = errbnd;
            rlist2[2] = area;
            continue;
        }
        if noext {
            continue;
        }
        erlarg -= erlast;
        if (b1 - a1).abs() > small {
            erlarg += erro12;
        }
        if !extrap {
            if (blist[maxerr] - alist[maxerr]).abs() > small {
                continue;
            }
            extrap = true;
            nrmax = 2;
        }
        if ierro != 3 && erlarg > ertest {
            let id = nrmax;
            let jupbnd = if last > 2 + limit / 2 {
                limit + 3 - last
            } else {
                last
            };
            let mut go_on = false;
            for _ in id..=jupbnd {
                maxerr = iord[nrmax];
                errmax = elist[maxerr];
                if (blist[maxerr] - alist[maxerr]).abs() > small {
                    go_on = true;
                    break;
                }
                nrmax += 1;
            }
            if go_on {
                continue;
            }
        }
        numrl2 += 1;
        rlist2[numrl2] = area;
        let (reseps, abseps) = qelg(&mut numrl2, &mut rlist2, &mut res3la, &mut nres);
        ktmin += 1;
        if ktmin > 5 && abserr < 1e-3 * errsum {
            ier = 5;
        }
        if abseps < abserr {
            ktmin = 0;
            abserr = abseps;
            result = reseps;
            correc = erlarg;
            ertest = epsabs.max(epsrel * reseps.abs());
            if abserr <= ertest {
                fell_through = false;
                break;
            }
        }
        if numrl2 == 1 {
            noext = true;
        }
        if ier == 5 {
            fell_through = false;
            break;
        }
        maxerr = iord[1];
        errmax = elist[maxerr];
        nrmax = 1;
        extrap = false;
        small *= 0.5;
        erlarg = errsum;
    }
    let _ = fell_through;
    let sum_result = |last: usize, rlist: &[f64]| -> f64 { rlist[1..=last].iter().sum() };
    let mut use_sum = converged_sum;
    if !use_sum {
        if abserr == OFLOW {
            use_sum = true;
        } else if ier + ierro != 0 {
            if ierro == 3 {
                abserr += correc;
            }
            if ier == 0 {
                ier = 3;
            }
            if result != 0.0 && area != 0.0 {
                if abserr / result.abs() > errsum / area.abs() {
                    use_sum = true;
                }
            } else if abserr > errsum {
                use_sum = true;
            } else if area == 0.0 {
                return (result, abserr, if ier > 2 { ier - 1 } else { ier });
            }
        }
        if !use_sum {
            if !(ksgn == -1 && result.abs().max(area.abs()) <= defabs * 0.01)
                && (0.01 > result / area || result / area > 100.0 || errsum > area.abs())
            {
                ier = 6;
            }
            return (result, abserr, if ier > 2 { ier - 1 } else { ier });
        }
    }
    let result = sum_result(last, &rlist);
    (result, errsum, if ier > 2 { ier - 1 } else { ier })
}

/// `scipy.integrate.quad(func, a, b)` with the defaults of SciPy (`epsabs = epsrel = 1.49e-8`, `limit = 50`), for finite and
/// infinite limits.
#[must_use]
pub fn quad(f: impl FnMut(f64) -> f64, a: f64, b: f64) -> QuadResult {
    quad_with(f, a, b, 1.49e-8, 1.49e-8, 50)
}

/// `quad` with explicit tolerances and a limit on the number of subintervals.
#[must_use]
pub fn quad_with(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
) -> QuadResult {
    if a == b {
        return QuadResult {
            value: 0.0,
            abserr: 0.0,
            neval: 0,
            ier: 0,
        };
    }
    if a.is_nan() || b.is_nan() {
        return QuadResult {
            value: f64::NAN,
            abserr: f64::NAN,
            neval: 0,
            ier: 6,
        };
    }
    if a > b {
        let r = quad_with(f, b, a, epsabs, epsrel, limit);
        return QuadResult {
            value: -r.value,
            ..r
        };
    }
    let mut neval = 0usize;
    let mut count = 0usize;
    let (value, abserr, ier) = if a.is_infinite() || b.is_infinite() {
        let (boun, inf) = match (a.is_infinite(), b.is_infinite()) {
            (true, true) => (0.0, 2),
            (false, true) => (a, 1),
            _ => (b, -1),
        };
        let mut rule = |lo: f64, hi: f64| qk15i(&mut f, boun, inf, lo, hi, &mut count);
        let (v, e, ier) = adapt(&mut rule, 0.0, 1.0, epsabs, epsrel, limit, &mut neval);
        (v, e, ier)
    } else {
        let mut rule = |lo: f64, hi: f64| qk21(&mut f, lo, hi, &mut count);
        adapt(&mut rule, a, b, epsabs, epsrel, limit, &mut neval)
    };
    QuadResult {
        value,
        abserr,
        neval: count,
        ier,
    }
}

/// `scipy.integrate.dblquad(func, a, b, gfun, hfun)`: `func(y, x)` over `x` in `[a, b]` and `y` in `[gfun(x), hfun(x)]`.
#[must_use]
pub fn dblquad(
    func: impl Fn(f64, f64) -> f64,
    a: f64,
    b: f64,
    gfun: impl Fn(f64) -> f64,
    hfun: impl Fn(f64) -> f64,
) -> QuadResult {
    quad(|x| quad(|y| func(y, x), gfun(x), hfun(x)).value, a, b)
}

/// `scipy.integrate.tplquad(func, a, b, gfun, hfun, qfun, rfun)`: `func(z, y, x)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn tplquad(
    func: impl Fn(f64, f64, f64) -> f64,
    a: f64,
    b: f64,
    gfun: impl Fn(f64) -> f64,
    hfun: impl Fn(f64) -> f64,
    qfun: impl Fn(f64, f64) -> f64,
    rfun: impl Fn(f64, f64) -> f64,
) -> QuadResult {
    quad(
        |x| {
            quad(
                |y| quad(|z| func(z, y, x), qfun(x, y), rfun(x, y)).value,
                gfun(x),
                hfun(x),
            )
            .value
        },
        a,
        b,
    )
}

/// `scipy.integrate.nquad(func, ranges)`: the integral over a box; `ranges[0]` is the range of the first argument of `func`, the
/// innermost integral.
#[must_use]
pub fn nquad(func: &dyn Fn(&[f64]) -> f64, ranges: &[(f64, f64)]) -> f64 {
    fn level(func: &dyn Fn(&[f64]) -> f64, ranges: &[(f64, f64)], point: &[f64]) -> f64 {
        let depth = ranges.len() - point.len();
        if depth == 0 {
            return func(point);
        }
        // the outermost remaining integral is over the last range not yet fixed
        let (lo, hi) = ranges[depth - 1];
        quad(
            |x| {
                let mut p = point.to_vec();
                p.insert(0, x);
                level(func, ranges, &p)
            },
            lo,
            hi,
        )
        .value
    }
    level(func, ranges, &[])
}
