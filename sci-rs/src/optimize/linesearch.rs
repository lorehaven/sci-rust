//! Line searches satisfying the Wolfe conditions: `line_search_wolfe1` (MINPACK-2's `dcsrch`) and `line_search_wolfe2` (a bracketing
//! search with cubic and quadratic interpolation).

use super::function::Objective;

/// The outcome of a line search.
pub(super) struct LineResult {
    /// The step, or `None` if the search failed.
    pub alpha: Option<f64>,
    /// The function value at the step.
    pub fval: f64,
    /// The function value at the start (the "old" value for the next search).
    pub old_fval: f64,
    /// The gradient at the last point tried.
    pub grad: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The function and its derivative along the line `xk + s * pk`.
struct Line<'a, 'b> {
    obj: &'a mut dyn Objective,
    xk: &'b [f64],
    pk: &'b [f64],
    gval: Vec<f64>,
    gval_alpha: Option<f64>,
}

impl Line<'_, '_> {
    fn point(&self, s: f64) -> Vec<f64> {
        self.xk
            .iter()
            .zip(self.pk)
            .map(|(x, p)| x + s * p)
            .collect()
    }

    fn phi(&mut self, s: f64) -> f64 {
        let x = self.point(s);
        self.obj.fun(&x)
    }

    fn derphi(&mut self, s: f64) -> f64 {
        let x = self.point(s);
        self.gval = self.obj.grad(&x);
        self.gval_alpha = Some(s);
        dot(&self.gval, self.pk)
    }
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[derive(Clone, Copy)]
struct Step {
    stx: f64,
    fx: f64,
    dx: f64,
    sty: f64,
    fy: f64,
    dy: f64,
    stp: f64,
    brackt: bool,
}

/// MINPACK-2 `dcstep`: a safeguarded step of the search.
#[allow(clippy::too_many_arguments)]
fn dcstep(mut s: Step, fp: f64, dp: f64, stpmin: f64, stpmax: f64) -> Step {
    let Step {
        stx,
        fx,
        dx,
        sty,
        fy,
        dy,
        stp,
        mut brackt,
    } = s;
    let sgnd = sign(dp) * sign(dx);
    let stpf;
    if fp > fx {
        let theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let sc = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = sc * ((theta / sc).powi(2) - (dx / sc) * (dp / sc)).sqrt();
        if stp < stx {
            gamma *= -1.0;
        }
        let p = (gamma - dx) + theta;
        let q = ((gamma - dx) + gamma) + dp;
        let r = p / q;
        let stpc = stx + r * (stp - stx);
        let stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
        stpf = if (stpc - stx).abs() <= (stpq - stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        brackt = true;
    } else if sgnd < 0.0 {
        let theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let sc = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = sc * ((theta / sc).powi(2) - (dx / sc) * (dp / sc)).sqrt();
        if stp > stx {
            gamma *= -1.0;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + dx;
        let r = p / q;
        let stpc = stp + r * (stx - stp);
        let stpq = stp + (dp / (dp - dx)) * (stx - stp);
        stpf = if (stpc - stp).abs() > (stpq - stp).abs() {
            stpc
        } else {
            stpq
        };
        brackt = true;
    } else if dp.abs() < dx.abs() {
        let theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let sc = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = sc * (0.0_f64.max((theta / sc).powi(2) - (dx / sc) * (dp / sc))).sqrt();
        if stp > stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            stp + r * (stx - stp)
        } else if stp > stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if brackt {
            let mut f = if (stpc - stp).abs() < (stpq - stp).abs() {
                stpc
            } else {
                stpq
            };
            if stp > stx {
                f = f.min(stp + 0.66 * (sty - stp));
            } else {
                f = f.max(stp + 0.66 * (sty - stp));
            }
            stpf = f;
        } else {
            let f = if (stpc - stp).abs() > (stpq - stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = f.clamp(stpmin, stpmax);
        }
    } else if brackt {
        let theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
        let sc = theta.abs().max(dy.abs()).max(dp.abs());
        let mut gamma = sc * ((theta / sc).powi(2) - (dy / sc) * (dp / sc)).sqrt();
        if stp > sty {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + dy;
        let r = p / q;
        stpf = stp + r * (sty - stp);
    } else if stp > stx {
        stpf = stpmax;
    } else {
        stpf = stpmin;
    }
    if fp > fx {
        s.sty = stp;
        s.fy = fp;
        s.dy = dp;
    } else {
        if sgnd < 0.0 {
            s.sty = stx;
            s.fy = fx;
            s.dy = dx;
        }
        s.stx = stp;
        s.fx = fp;
        s.dx = dp;
    }
    s.stp = stpf;
    s.brackt = brackt;
    s
}

/// The `dcsrch` iteration: returns the step, or `None` for a warning or error.
#[allow(clippy::too_many_arguments)]
fn dcsrch(
    line: &mut Line<'_, '_>,
    alpha1: f64,
    phi0: f64,
    derphi0: f64,
    ftol: f64,
    gtol: f64,
    xtol: f64,
    stpmin: f64,
    stpmax: f64,
    maxiter: usize,
) -> (Option<f64>, f64) {
    let (p5, p66, xtrapl, xtrapu) = (0.5, 0.66, 1.1, 4.0);
    let mut stp = alpha1;
    let (mut phi1, mut derphi1) = (phi0, derphi0);
    // START
    if stp < stpmin
        || stp > stpmax
        || derphi1 >= 0.0
        || ftol < 0.0
        || gtol < 0.0
        || xtol < 0.0
        || stpmin < 0.0
        || stpmax < stpmin
    {
        return (None, phi1);
    }
    let finit = phi1;
    let ginit = derphi1;
    let gtest = ftol * ginit;
    let mut width = stpmax - stpmin;
    let mut width1 = width / p5;
    let mut st = Step {
        stx: 0.0,
        fx: finit,
        dx: ginit,
        sty: 0.0,
        fy: finit,
        dy: ginit,
        stp,
        brackt: false,
    };
    let mut stage = 1;
    let mut stmin = 0.0;
    let mut stmax = stp + xtrapu * stp;
    // the first "FG" request
    if !stp.is_finite() {
        return (None, phi1);
    }
    phi1 = line.phi(stp);
    derphi1 = line.derphi(stp);
    for _ in 1..maxiter {
        let (f, g) = (phi1, derphi1);
        let ftest = finit + stp * gtest;
        if stage == 1 && f <= ftest && g >= 0.0 {
            stage = 2;
        }
        let mut stop = false;
        if st.brackt && (stp <= stmin || stp >= stmax) {
            stop = true;
        }
        if st.brackt && stmax - stmin <= xtol * stmax {
            stop = true;
        }
        if stp == stpmax && f <= ftest && g <= gtest {
            stop = true;
        }
        if stp == stpmin && (f > ftest || g >= gtest) {
            stop = true;
        }
        if stop {
            return (None, phi1);
        }
        if f <= ftest && g.abs() <= gtol * -ginit {
            return (Some(stp), phi1);
        }
        let new = if stage == 1 && f <= st.fx && f > ftest {
            let fm = f - stp * gtest;
            let fxm = st.fx - st.stx * gtest;
            let fym = st.fy - st.sty * gtest;
            let gm = g - gtest;
            let gxm = st.dx - gtest;
            let gym = st.dy - gtest;
            let tmp = Step {
                stx: st.stx,
                fx: fxm,
                dx: gxm,
                sty: st.sty,
                fy: fym,
                dy: gym,
                stp,
                brackt: st.brackt,
            };
            let mut r = dcstep(tmp, fm, gm, stmin, stmax);
            r.fx += r.stx * gtest;
            r.fy += r.sty * gtest;
            r.dx += gtest;
            r.dy += gtest;
            r
        } else {
            let tmp = Step { stp, ..st };
            dcstep(tmp, f, g, stmin, stmax)
        };
        st = new;
        stp = st.stp;
        if st.brackt {
            if (st.sty - st.stx).abs() >= p66 * width1 {
                stp = st.stx + p5 * (st.sty - st.stx);
            }
            width1 = width;
            width = (st.sty - st.stx).abs();
        }
        if st.brackt {
            stmin = st.stx.min(st.sty);
            stmax = st.stx.max(st.sty);
        } else {
            stmin = stp + xtrapl * (stp - st.stx);
            stmax = stp + xtrapu * (stp - st.stx);
        }
        stp = stp.clamp(stpmin, stpmax);
        if (st.brackt && (stp <= stmin || stp >= stmax))
            || (st.brackt && stmax - stmin <= xtol * stmax)
        {
            stp = st.stx;
        }
        if !stp.is_finite() {
            return (None, phi1);
        }
        phi1 = line.phi(stp);
        derphi1 = line.derphi(stp);
    }
    (None, phi1)
}

/// `scipy.optimize.line_search_wolfe1`.
#[allow(clippy::too_many_arguments)]
pub(super) fn line_search_wolfe1(
    obj: &mut dyn Objective,
    xk: &[f64],
    pk: &[f64],
    gfk: &[f64],
    old_fval: f64,
    old_old_fval: Option<f64>,
    c1: f64,
    c2: f64,
    amax: f64,
    amin: f64,
) -> LineResult {
    let xtol = 1e-14;
    let mut line = Line {
        obj,
        xk,
        pk,
        gval: gfk.to_vec(),
        gval_alpha: None,
    };
    let derphi0 = dot(gfk, pk);
    let phi0 = old_fval;
    let alpha1 = match old_old_fval {
        Some(o) if derphi0 != 0.0 => {
            let a = (1.0_f64).min(1.01 * 2.0 * (phi0 - o) / derphi0);
            if a < 0.0 { 1.0 } else { a }
        }
        _ => 1.0,
    };
    let (stp, phi1) = dcsrch(
        &mut line, alpha1, phi0, derphi0, c1, c2, xtol, amin, amax, 100,
    );
    LineResult {
        alpha: stp,
        fval: phi1,
        old_fval: phi0,
        grad: line.gval,
    }
}

fn cubicmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    let cc = fpa;
    let db = b - a;
    let dc = c - a;
    let denom = (db * dc).powi(2) * (db - dc);
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    let v0 = fb - fa - cc * db;
    let v1 = fc - fa - cc * dc;
    let mut aa = dc.powi(2) * v0 + (-db.powi(2)) * v1;
    let mut bb = (-dc.powi(3)) * v0 + db.powi(3) * v1;
    aa /= denom;
    bb /= denom;
    let radical = bb * bb - 3.0 * aa * cc;
    if radical < 0.0 || aa == 0.0 {
        return None;
    }
    let xmin = a + (-bb + radical.sqrt()) / (3.0 * aa);
    xmin.is_finite().then_some(xmin)
}

fn quadmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    let db = b - a;
    let bb = (fb - fa - fpa * db) / (db * db);
    if bb == 0.0 || !bb.is_finite() {
        return None;
    }
    let xmin = a - fpa / (2.0 * bb);
    xmin.is_finite().then_some(xmin)
}

/// An extra acceptance condition: `(alpha, x, phi, gradient)`.
pub(super) type Extra<'e> = Option<&'e mut dyn FnMut(f64, &[f64], f64, &[f64]) -> bool>;

#[allow(clippy::too_many_arguments)]
fn zoom(
    line: &mut Line<'_, '_>,
    mut a_lo: f64,
    mut a_hi: f64,
    mut phi_lo: f64,
    mut phi_hi: f64,
    mut derphi_lo: f64,
    phi0: f64,
    derphi0: f64,
    c1: f64,
    c2: f64,
    extra: &mut dyn FnMut(&mut Line<'_, '_>, f64, f64) -> bool,
) -> Option<(f64, f64)> {
    let maxiter = 10;
    let (delta1, delta2) = (0.2, 0.1);
    let mut i = 0;
    let mut phi_rec = phi0;
    let mut a_rec = 0.0;
    let mut a_j = 0.0;
    let mut cchk = 0.0;
    loop {
        let dalpha = a_hi - a_lo;
        let (a, b) = if dalpha < 0.0 {
            (a_hi, a_lo)
        } else {
            (a_lo, a_hi)
        };
        let mut cand: Option<f64> = None;
        if i > 0 {
            cchk = delta1 * dalpha;
            cand = cubicmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi, a_rec, phi_rec);
        }
        let need_quad =
            i == 0 || cand.is_none() || cand.is_some_and(|v| v > b - cchk || v < a + cchk);
        if need_quad {
            let qchk = delta2 * dalpha;
            let q = quadmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi);
            a_j = match q {
                Some(v) if !(v > b - qchk || v < a + qchk) => v,
                _ => a_lo + 0.5 * dalpha,
            };
        } else if let Some(v) = cand {
            a_j = v;
        }
        let phi_aj = line.phi(a_j);
        if phi_aj > phi0 + c1 * a_j * derphi0 || phi_aj >= phi_lo {
            phi_rec = phi_hi;
            a_rec = a_hi;
            a_hi = a_j;
            phi_hi = phi_aj;
        } else {
            let derphi_aj = line.derphi(a_j);
            if derphi_aj.abs() <= -c2 * derphi0 && extra(line, a_j, phi_aj) {
                return Some((a_j, phi_aj));
            }
            if derphi_aj * (a_hi - a_lo) >= 0.0 {
                phi_rec = phi_hi;
                a_rec = a_hi;
                a_hi = a_lo;
                phi_hi = phi_lo;
            } else {
                phi_rec = phi_lo;
                a_rec = a_lo;
            }
            a_lo = a_j;
            phi_lo = phi_aj;
            derphi_lo = derphi_aj;
        }
        i += 1;
        if i > maxiter {
            return None;
        }
    }
}

/// `scipy.optimize.line_search_wolfe2`.
#[allow(clippy::too_many_arguments)]
pub(super) fn line_search_wolfe2(
    obj: &mut dyn Objective,
    xk: &[f64],
    pk: &[f64],
    gfk: &[f64],
    old_fval: f64,
    old_old_fval: Option<f64>,
    c1: f64,
    c2: f64,
    amax: Option<f64>,
    mut extra_condition: Extra<'_>,
) -> LineResult {
    let maxiter = 10;
    let mut line = Line {
        obj,
        xk,
        pk,
        gval: Vec::new(),
        gval_alpha: None,
    };
    let derphi0 = dot(gfk, pk);
    let mut phi0 = old_fval;
    let old_phi0 = old_old_fval;
    let mut alpha0 = 0.0;
    let mut alpha1 = match old_phi0 {
        Some(o) if derphi0 != 0.0 => (1.0_f64).min(1.01 * 2.0 * (phi0 - o) / derphi0),
        _ => 1.0,
    };
    if alpha1 < 0.0 {
        alpha1 = 1.0;
    }
    if let Some(m) = amax {
        alpha1 = alpha1.min(m);
    }
    let mut phi_a1 = line.phi(alpha1);
    let mut phi_a0 = phi0;
    let mut derphi_a0 = derphi0;
    let mut extra = |line: &mut Line<'_, '_>, alpha: f64, phi: f64| -> bool {
        match extra_condition.as_mut() {
            None => true,
            Some(c) => {
                if line.gval_alpha != Some(alpha) {
                    line.derphi(alpha);
                }
                let x = line.point(alpha);
                c(alpha, &x, phi, &line.gval)
            }
        }
    };
    let mut result: Option<(f64, f64, bool)> = None; // alpha, phi, converged
    let mut broke = false;
    for i in 0..maxiter {
        if alpha1 == 0.0 || amax.is_some_and(|m| alpha0 > m) {
            let phi_star = phi0;
            phi0 = old_phi0.unwrap_or(f64::NAN);
            let g = std::mem::take(&mut line.gval);
            return LineResult {
                alpha: None,
                fval: phi_star,
                old_fval: phi0,
                grad: g,
            };
        }
        let not_first = i > 0;
        if phi_a1 > phi0 + c1 * alpha1 * derphi0 || (phi_a1 >= phi_a0 && not_first) {
            result = zoom(
                &mut line, alpha0, alpha1, phi_a0, phi_a1, derphi_a0, phi0, derphi0, c1, c2,
                &mut extra,
            )
            .map(|(a, p)| (a, p, true));
            broke = true;
            break;
        }
        let derphi_a1 = line.derphi(alpha1);
        if derphi_a1.abs() <= -c2 * derphi0 && extra(&mut line, alpha1, phi_a1) {
            result = Some((alpha1, phi_a1, true));
            broke = true;
            break;
        }
        if derphi_a1 >= 0.0 {
            result = zoom(
                &mut line, alpha1, alpha0, phi_a1, phi_a0, derphi_a1, phi0, derphi0, c1, c2,
                &mut extra,
            )
            .map(|(a, p)| (a, p, true));
            broke = true;
            break;
        }
        let mut alpha2 = 2.0 * alpha1;
        if let Some(m) = amax {
            alpha2 = alpha2.min(m);
        }
        alpha0 = alpha1;
        alpha1 = alpha2;
        phi_a0 = phi_a1;
        phi_a1 = line.phi(alpha1);
        derphi_a0 = derphi_a1;
    }
    if !broke {
        // the search did not converge within `maxiter`: the last step is returned without a gradient
        return LineResult {
            alpha: Some(alpha1),
            fval: phi_a1,
            old_fval: phi0,
            grad: Vec::new(),
        };
    }
    match result {
        Some((a, p, _)) => LineResult {
            alpha: Some(a),
            fval: p,
            old_fval: phi0,
            grad: line.gval,
        },
        None => LineResult {
            alpha: None,
            fval: phi_a1,
            old_fval: phi0,
            grad: Vec::new(),
        },
    }
}
