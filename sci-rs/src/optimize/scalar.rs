//! Scalar root finding (`bisect`, `ridder`, `brentq`, `brenth`, `newton`) and scalar minimisation (`brent`, `golden`,
//! `fminbound`, `bracket`).

use crate::{ErrorKind, NumError, Result};

fn runtime(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Runtime, message)
}

fn value(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// How a root finder ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootResults {
    /// The root.
    pub root: f64,
    /// The number of iterations.
    pub iterations: usize,
    /// The number of evaluations of the function.
    pub function_calls: usize,
    /// Whether the method converged.
    pub converged: bool,
}

fn sign_bit(x: f64) -> bool {
    x.is_sign_negative()
}

fn check_bracket(xtol: f64, rtol: f64, maxiter: usize) -> Result<()> {
    if xtol <= 0.0 {
        return Err(value(format!("xtol too small ({xtol:e} <= 0)")));
    }
    if rtol < 4.0 * f64::EPSILON {
        return Err(value(format!(
            "rtol too small ({rtol:e} < {:e})",
            4.0 * f64::EPSILON
        )));
    }
    let _ = maxiter;
    Ok(())
}

fn finish(
    root: f64,
    iterations: usize,
    calls: usize,
    converged: bool,
    what: &str,
    maxiter: usize,
) -> Result<RootResults> {
    if converged {
        Ok(RootResults {
            root,
            iterations,
            function_calls: calls,
            converged,
        })
    } else {
        Err(runtime(format!(
            "Failed to converge after {maxiter} iterations.{what}"
        )))
    }
}

/// `scipy.optimize.bisect(f, a, b, xtol, rtol, maxiter)`.
///
/// # Errors
/// `ValueError` if `f(a)` and `f(b)` have the same sign or the tolerances are too small; `RuntimeError` if it does not converge.
pub fn bisect(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<RootResults> {
    check_bracket(xtol, rtol, maxiter)?;
    let (mut xa, xb) = (a, b);
    let fa = f(xa);
    let fb = f(xb);
    let mut calls = 2;
    if fa * fb > 0.0 {
        return Err(value("f(a) and f(b) must have different signs"));
    }
    if fa == 0.0 {
        return Ok(RootResults {
            root: xa,
            iterations: 0,
            function_calls: calls,
            converged: true,
        });
    }
    if fb == 0.0 {
        return Ok(RootResults {
            root: xb,
            iterations: 0,
            function_calls: calls,
            converged: true,
        });
    }
    let mut dm = xb - xa;
    for i in 0..maxiter {
        dm *= 0.5;
        let xm = xa + dm;
        let fm = f(xm);
        calls += 1;
        if fm * fa >= 0.0 {
            xa = xm;
        }
        if fm == 0.0 || dm.abs() < xtol + rtol * xm.abs() {
            return Ok(RootResults {
                root: xm,
                iterations: i + 1,
                function_calls: calls,
                converged: true,
            });
        }
    }
    finish(xa, maxiter, calls, false, "", maxiter)
}

/// `scipy.optimize.ridder(f, a, b, xtol, rtol, maxiter)`.
///
/// # Errors
/// As [`bisect`].
pub fn ridder(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<RootResults> {
    check_bracket(xtol, rtol, maxiter)?;
    let (mut xa, mut xb) = (a, b);
    let mut fa = f(xa);
    let mut fb = f(xb);
    let mut calls = 2;
    if fa * fb > 0.0 {
        return Err(value("f(a) and f(b) must have different signs"));
    }
    if fa == 0.0 {
        return Ok(RootResults {
            root: xa,
            iterations: 0,
            function_calls: calls,
            converged: true,
        });
    }
    if fb == 0.0 {
        return Ok(RootResults {
            root: xb,
            iterations: 0,
            function_calls: calls,
            converged: true,
        });
    }
    let mut tol = xtol + rtol * 0.5 * (xa + xb);
    let mut xn = 0.0;
    for i in 0..maxiter {
        let dm = 0.5 * (xb - xa);
        let xm = xa + dm;
        let fm = f(xm);
        let sgn = if fb - fa < 0.0 { -1.0 } else { 1.0 };
        let dn = sgn * dm * fm / (fm * fm - fa * fb).sqrt();
        let step = dn.abs().min(dm.abs() - 0.5 * tol);
        xn = xm - if dn < 0.0 { -step } else { step };
        let fn_ = f(xn);
        calls += 2;
        if sign_bit(fn_) != sign_bit(fm) {
            xa = xn;
            fa = fn_;
            xb = xm;
            fb = fm;
        } else if sign_bit(fn_) != sign_bit(fa) {
            xb = xn;
            fb = fn_;
        } else {
            xa = xn;
            fa = fn_;
        }
        tol = xtol + rtol * xn;
        if fn_ == 0.0 || (xb - xa).abs() < tol {
            return Ok(RootResults {
                root: xn,
                iterations: i + 1,
                function_calls: calls,
                converged: true,
            });
        }
    }
    finish(xn, maxiter, calls, false, "", maxiter)
}

fn brent_family(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
    harmonic: bool,
) -> Result<RootResults> {
    check_bracket(xtol, rtol, maxiter)?;
    let (mut xpre, mut xcur) = (a, b);
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    let mut fpre = f(xpre);
    let mut fcur = f(xcur);
    let mut calls = 2;
    if fpre == 0.0 {
        return Ok(RootResults {
            root: xpre,
            iterations: 0,
            function_calls: calls,
            converged: true,
        });
    }
    if fcur == 0.0 {
        return Ok(RootResults {
            root: xcur,
            iterations: 0,
            function_calls: calls,
            converged: true,
        });
    }
    if sign_bit(fpre) == sign_bit(fcur) {
        return Err(value("f(a) and f(b) must have different signs"));
    }
    for i in 0..maxiter {
        if fpre != 0.0 && fcur != 0.0 && sign_bit(fpre) != sign_bit(fcur) {
            xblk = xpre;
            fblk = fpre;
            scur = xcur - xpre;
            spre = scur;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return Ok(RootResults {
                root: xcur,
                iterations: i + 1,
                function_calls: calls,
                converged: true,
            });
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                if harmonic {
                    -fcur * (fblk - fpre) / (fblk * dpre - fpre * dblk)
                } else {
                    -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
                }
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur);
        calls += 1;
    }
    finish(xcur, maxiter, calls, false, "", maxiter)
}

/// `scipy.optimize.brentq(f, a, b, xtol, rtol, maxiter)`: Brent's method.
///
/// # Errors
/// As [`bisect`].
pub fn brentq(
    f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<RootResults> {
    brent_family(f, a, b, xtol, rtol, maxiter, false)
}

/// `scipy.optimize.brenth(f, a, b, xtol, rtol, maxiter)`: Brent's method with hyperbolic extrapolation.
///
/// # Errors
/// As [`bisect`].
pub fn brenth(
    f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<RootResults> {
    brent_family(f, a, b, xtol, rtol, maxiter, true)
}

fn close(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}

/// `scipy.optimize.newton(func, x0, fprime, fprime2, tol, rtol, maxiter)`: Newton-Raphson with a derivative, Halley's method with a
/// second derivative, the secant method without one.
///
/// # Errors
/// `ValueError` for bad arguments; `RuntimeError` for a zero derivative or no convergence.
#[allow(clippy::too_many_arguments)]
pub fn newton(
    mut func: impl FnMut(f64) -> f64,
    x0: f64,
    mut fprime: Option<&mut dyn FnMut(f64) -> f64>,
    mut fprime2: Option<&mut dyn FnMut(f64) -> f64>,
    x1: Option<f64>,
    tol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<RootResults> {
    if tol <= 0.0 {
        return Err(value(format!("tol too small ({tol:e} <= 0)")));
    }
    if maxiter < 1 {
        return Err(value("maxiter must be greater than 0"));
    }
    let mut p0 = x0;
    let mut calls = 0usize;
    let mut p = p0;
    let mut itr = 0usize;
    if let Some(fp) = fprime.as_mut() {
        for i in 0..maxiter {
            itr = i;
            let fval = func(p0);
            calls += 1;
            if fval == 0.0 {
                return Ok(RootResults {
                    root: p0,
                    iterations: i,
                    function_calls: calls,
                    converged: true,
                });
            }
            let fder = fp(p0);
            calls += 1;
            if fder == 0.0 {
                return Err(runtime(format!(
                    "Derivative was zero. Failed to converge after {} iterations, value is {p0}.",
                    i + 1
                )));
            }
            let mut step = fval / fder;
            if let Some(f2) = fprime2.as_mut() {
                let fder2 = f2(p0);
                calls += 1;
                let adj = step * fder2 / fder / 2.0;
                if adj.abs() < 1.0 {
                    step /= 1.0 - adj;
                }
            }
            p = p0 - step;
            if close(p, p0, rtol, tol) {
                return Ok(RootResults {
                    root: p,
                    iterations: i + 1,
                    function_calls: calls,
                    converged: true,
                });
            }
            p0 = p;
        }
    } else {
        let mut p1 = if let Some(x1) = x1 {
            if x1 == x0 {
                return Err(value("x1 and x0 must be different"));
            }
            x1
        } else {
            let eps = 1e-4;
            let mut v = x0 * (1.0 + eps);
            v += if v >= 0.0 { eps } else { -eps };
            v
        };
        let mut q0 = func(p0);
        let mut q1 = func(p1);
        calls += 2;
        if q1.abs() < q0.abs() {
            std::mem::swap(&mut p0, &mut p1);
            std::mem::swap(&mut q0, &mut q1);
        }
        for i in 0..maxiter {
            itr = i;
            if q1 == q0 {
                if p1 != p0 {
                    return Err(runtime(format!(
                        "Tolerance of {} reached. Failed to converge after {} iterations, value is {p1}.",
                        p1 - p0,
                        i + 1
                    )));
                }
                p = (p1 + p0) / 2.0;
                return Ok(RootResults {
                    root: p,
                    iterations: i + 1,
                    function_calls: calls,
                    converged: false,
                });
            }
            p = if q1.abs() > q0.abs() {
                (-q0 / q1 * p1 + p0) / (1.0 - q0 / q1)
            } else {
                (-q1 / q0 * p0 + p1) / (1.0 - q1 / q0)
            };
            if close(p, p1, rtol, tol) {
                return Ok(RootResults {
                    root: p,
                    iterations: i + 1,
                    function_calls: calls,
                    converged: true,
                });
            }
            p0 = p1;
            q0 = q1;
            p1 = p;
            q1 = func(p1);
            calls += 1;
        }
    }
    Err(runtime(format!(
        "Failed to converge after {} iterations, value is {p}.",
        itr + 1
    )))
}

// ---------------------------------------------------------------------------------------------------------------------
// minimisation

/// The outcome of a scalar minimisation.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarMin {
    /// The minimiser.
    pub x: f64,
    /// The value there.
    pub fun: f64,
    /// Iterations.
    pub nit: usize,
    /// Function evaluations.
    pub nfev: usize,
    /// Whether the method converged.
    pub success: bool,
}

/// A bracketing triple: `f(xb) < f(xa)` and `f(xb) < f(xc)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bracket {
    /// The left point.
    pub xa: f64,
    /// The middle point.
    pub xb: f64,
    /// The right point.
    pub xc: f64,
    /// `f(xa)`.
    pub fa: f64,
    /// `f(xb)`.
    pub fb: f64,
    /// `f(xc)`.
    pub fc: f64,
    /// Function evaluations.
    pub funcalls: usize,
}

/// `scipy.optimize.bracket(func, xa, xb, grow_limit, maxiter)`.
///
/// # Errors
/// `RuntimeError` if no bracket is found.
pub fn bracket(
    func: impl FnMut(f64) -> f64,
    xa: f64,
    xb: f64,
    grow_limit: f64,
    maxiter: usize,
) -> Result<Bracket> {
    match bracket_raw(func, xa, xb, grow_limit, maxiter) {
        Ok(b) => Ok(b),
        Err(BracketFailure::Runtime(m)) => Err(runtime(m)),
        Err(BracketFailure::NoBracket(_)) => Err(runtime(
            "The algorithm terminated without finding a valid bracket. Consider trying different initial points.",
        )),
    }
}

/// Why `bracket` failed.
pub(super) enum BracketFailure {
    /// The iteration limit was reached.
    Runtime(&'static str),
    /// The triple found is not a bracket; the data of the attempt.
    NoBracket(Bracket),
}

pub(super) fn bracket_raw(
    mut func: impl FnMut(f64) -> f64,
    xa: f64,
    xb: f64,
    grow_limit: f64,
    maxiter: usize,
) -> std::result::Result<Bracket, BracketFailure> {
    #[allow(clippy::approx_constant)]
    // SciPy's `_gold` is this truncated literal; parity needs it exactly
    let gold = 1.618_034;
    let verysmall = 1e-21;
    let (mut xa, mut xb) = (xa, xb);
    let mut fa = func(xa);
    let mut fb = func(xb);
    if fa < fb {
        std::mem::swap(&mut xa, &mut xb);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut xc = xb + gold * (xb - xa);
    let mut fc = func(xc);
    let mut funcalls = 3usize;
    let mut iter = 0usize;
    while fc < fb {
        let tmp1 = (xb - xa) * (fb - fc);
        let tmp2 = (xb - xc) * (fb - fa);
        let val = tmp2 - tmp1;
        let denom = if val.abs() < verysmall {
            2.0 * verysmall
        } else {
            2.0 * val
        };
        let mut w = xb - ((xb - xc) * tmp2 - (xb - xa) * tmp1) / denom;
        let wlim = xb + grow_limit * (xc - xb);
        if iter > maxiter {
            return Err(BracketFailure::Runtime(
                "No valid bracket was found before the iteration limit was reached. Consider trying different initial points or increasing `maxiter`.",
            ));
        }
        iter += 1;
        let fw;
        if (w - xc) * (xb - w) > 0.0 {
            let f1 = func(w);
            funcalls += 1;
            if f1 < fc {
                xa = xb;
                xb = w;
                fa = fb;
                fb = f1;
                break;
            } else if f1 > fb {
                xc = w;
                fc = f1;
                break;
            }
            w = xc + gold * (xc - xb);
            fw = func(w);
            funcalls += 1;
        } else if (w - wlim) * (wlim - xc) >= 0.0 {
            w = wlim;
            fw = func(w);
            funcalls += 1;
        } else if (w - wlim) * (xc - w) > 0.0 {
            let mut f1 = func(w);
            funcalls += 1;
            if f1 < fc {
                xb = xc;
                xc = w;
                w = xc + gold * (xc - xb);
                fb = fc;
                fc = f1;
                f1 = func(w);
                funcalls += 1;
            }
            fw = f1;
        } else {
            w = xc + gold * (xc - xb);
            fw = func(w);
            funcalls += 1;
        }
        xa = xb;
        xb = xc;
        xc = w;
        fa = fb;
        fb = fc;
        fc = fw;
    }
    let cond1 = (fb < fc && fb <= fa) || (fb < fa && fb <= fc);
    let cond2 = (xa < xb && xb < xc) || (xc < xb && xb < xa);
    let cond3 = xa.is_finite() && xb.is_finite() && xc.is_finite();
    let found = Bracket {
        xa,
        xb,
        xc,
        fa,
        fb,
        fc,
        funcalls,
    };
    if !(cond1 && cond2 && cond3) {
        return Err(BracketFailure::NoBracket(found));
    }
    Ok(found)
}

/// The bracketing interval of `brent` and `golden`: nothing (found from 0 and 1), two starting points, or a triple.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Brack {
    /// Search from `0` and `1`.
    Default,
    /// Search from two points.
    Pair(f64, f64),
    /// A bracketing triple.
    Triple(f64, f64, f64),
}

fn get_bracket(func: &mut dyn FnMut(f64) -> f64, brack: Brack) -> Result<Bracket> {
    match brack {
        Brack::Default => bracket(&mut *func, 0.0, 1.0, 110.0, 1000),
        Brack::Pair(a, b) => bracket(&mut *func, a, b, 110.0, 1000),
        Brack::Triple(xa, xb, xc) => {
            let (xa, xc) = if xa > xc { (xc, xa) } else { (xa, xc) };
            if !(xa < xb && xb < xc) {
                return Err(value(
                    "Bracketing values (xa, xb, xc) do not fulfill this requirement: (xa < xb) and (xb < xc)",
                ));
            }
            let fa = func(xa);
            let fb = func(xb);
            let fc = func(xc);
            if !(fb < fa && fb < fc) {
                return Err(value(
                    "Bracketing values (xa, xb, xc) do not fulfill this requirement: (f(xb) < f(xa)) and (f(xb) < f(xc))",
                ));
            }
            Ok(Bracket {
                xa,
                xb,
                xc,
                fa,
                fb,
                fc,
                funcalls: 3,
            })
        }
    }
}

/// `scipy.optimize.minimize_scalar(method='brent')` / `scipy.optimize.brent`: Brent's method. `tol` is `xtol` (`1.48e-8`).
///
/// # Errors
/// `ValueError` for a bad bracket or a negative tolerance; `RuntimeError` if no bracket is found (SciPy returns the best of the three
/// points found with `success = False`; that case is returned as `Ok` with `success` false).
pub fn brent(
    mut func: impl FnMut(f64) -> f64,
    brack: Brack,
    tol: f64,
    maxiter: usize,
) -> Result<ScalarMin> {
    if tol < 0.0 {
        return Err(value(format!("tolerance should be >= 0, got {tol:?}")));
    }
    let b = get_bracket(&mut func, brack)?;
    Ok(brent_from_bracket(func, b, tol, maxiter))
}

/// Brent's minimisation from a known bracket.
fn brent_from_bracket(
    mut func: impl FnMut(f64) -> f64,
    b: Bracket,
    tol: f64,
    maxiter: usize,
) -> ScalarMin {
    let (mintol, cg) = (1.0e-11, 0.381_966_0);
    let Bracket {
        xa,
        xb,
        xc,
        fb,
        mut funcalls,
        ..
    } = b;
    let (mut x, mut w, mut v) = (xb, xb, xb);
    let (mut fw, mut fv, mut fx) = (fb, fb, fb);
    let (mut a, mut bb) = if xa < xc { (xa, xc) } else { (xc, xa) };
    let mut deltax = 0.0_f64;
    let mut rat = 0.0;
    let mut iter = 0usize;
    while iter < maxiter {
        let tol1 = tol * x.abs() + mintol;
        let tol2 = 2.0 * tol1;
        let xmid = 0.5 * (a + bb);
        if (x - xmid).abs() < tol2 - 0.5 * (bb - a) {
            break;
        }
        if deltax.abs() <= tol1 {
            deltax = if x >= xmid { a - x } else { bb - x };
            rat = cg * deltax;
        } else {
            let tmp1 = (x - w) * (fx - fv);
            let mut tmp2 = (x - v) * (fx - fw);
            let mut p = (x - v) * tmp2 - (x - w) * tmp1;
            tmp2 = 2.0 * (tmp2 - tmp1);
            if tmp2 > 0.0 {
                p = -p;
            }
            tmp2 = tmp2.abs();
            let dx_temp = deltax;
            deltax = rat;
            if p > tmp2 * (a - x) && p < tmp2 * (bb - x) && p.abs() < (0.5 * tmp2 * dx_temp).abs() {
                rat = p * 1.0 / tmp2;
                let u = x + rat;
                if (u - a) < tol2 || (bb - u) < tol2 {
                    rat = if xmid - x >= 0.0 { tol1 } else { -tol1 };
                }
            } else {
                deltax = if x >= xmid { a - x } else { bb - x };
                rat = cg * deltax;
            }
        }
        let u = if rat.abs() < tol1 {
            if rat >= 0.0 { x + tol1 } else { x - tol1 }
        } else {
            x + rat
        };
        let fu = func(u);
        funcalls += 1;
        if fu > fx {
            if u < x {
                a = u;
            } else {
                bb = u;
            }
            if fu <= fw || w == x {
                v = w;
                w = u;
                fv = fw;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        } else {
            if u >= x {
                a = x;
            } else {
                bb = x;
            }
            v = w;
            w = x;
            x = u;
            fv = fw;
            fw = fx;
            fx = fu;
        }
        iter += 1;
    }
    let success = iter < maxiter && !(x.is_nan() || fx.is_nan());
    ScalarMin {
        x,
        fun: fx,
        nit: iter,
        nfev: funcalls,
        success,
    }
}

/// `scipy.optimize.minimize_scalar(method='golden')` / `scipy.optimize.golden`: golden-section search. `tol` is `xtol` (`1.49e-8`).
///
/// # Errors
/// As [`brent`].
pub fn golden(
    mut func: impl FnMut(f64) -> f64,
    brack: Brack,
    tol: f64,
    maxiter: usize,
) -> Result<ScalarMin> {
    let b = get_bracket(&mut func, brack)?;
    let Bracket {
        xa,
        xb,
        xc,
        mut funcalls,
        ..
    } = b;
    let gr = 0.618_033_99;
    let gc = 1.0 - gr;
    let mut x3 = xc;
    let mut x0 = xa;
    let (mut x1, mut x2);
    if (xc - xb).abs() > (xb - xa).abs() {
        x1 = xb;
        x2 = xb + gc * (xc - xb);
    } else {
        x2 = xb;
        x1 = xb - gc * (xb - xa);
    }
    let mut f1 = func(x1);
    let mut f2 = func(x2);
    funcalls += 2;
    let mut nit = 0usize;
    for _ in 0..maxiter {
        if (x3 - x0).abs() <= tol * (x1.abs() + x2.abs()) {
            break;
        }
        if f2 < f1 {
            x0 = x1;
            x1 = x2;
            x2 = gr * x1 + gc * x3;
            f1 = f2;
            f2 = func(x2);
        } else {
            x3 = x2;
            x2 = x1;
            x1 = gr * x2 + gc * x0;
            f2 = f1;
            f1 = func(x1);
        }
        funcalls += 1;
        nit += 1;
    }
    let (xmin, fval) = if f1 < f2 { (x1, f1) } else { (x2, f2) };
    let success = nit < maxiter && !(fval.is_nan() || xmin.is_nan());
    Ok(ScalarMin {
        x: xmin,
        fun: fval,
        nit,
        nfev: funcalls,
        success,
    })
}

/// `scipy.optimize.fminbound(func, x1, x2, xtol, maxfun)` (`minimize_scalar(method='bounded')`): Brent's method within bounds.
///
/// # Errors
/// `ValueError` for bounds that are not finite or are reversed.
pub fn fminbound(
    mut func: impl FnMut(f64) -> f64,
    x1: f64,
    x2: f64,
    xatol: f64,
    maxfun: usize,
) -> Result<ScalarMin> {
    if !(x1.is_finite() && x2.is_finite()) {
        return Err(value("Optimization bounds must be finite scalars."));
    }
    if x1 > x2 {
        return Err(value("The lower bound exceeds the upper bound."));
    }
    let sqrt_eps = 2.2e-16_f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0_f64.sqrt());
    let (mut a, mut b) = (x1, x2);
    let mut fulc = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0.0_f64, 0.0_f64);
    let mut x = xf;
    let mut fx = func(x);
    let mut num = 1usize;
    let mut fu = f64::INFINITY;
    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
    let mut tol2 = 2.0 * tol1;
    let mut flag = 0;
    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden_step = true;
        if e.abs() > tol1 {
            golden_step = false;
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = rat;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = (p + 0.0) / q;
                x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2 {
                    let d = xm - xf;
                    let si = (if d > 0.0 {
                        1.0
                    } else if d < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }) + f64::from(u8::from(d == 0.0));
                    rat = tol1 * si;
                }
            } else {
                golden_step = true;
            }
        }
        if golden_step {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let si = (if rat > 0.0 {
            1.0
        } else if rat < 0.0 {
            -1.0
        } else {
            0.0
        }) + f64::from(u8::from(rat == 0.0));
        x = xf + si * rat.abs().max(tol1);
        fu = func(x);
        num += 1;
        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            fulc = nfc;
            ffulc = fnfc;
            nfc = xf;
            fnfc = fx;
            xf = x;
            fx = fu;
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                fulc = nfc;
                ffulc = fnfc;
                nfc = x;
                fnfc = fu;
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                fulc = x;
                ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if num >= maxfun {
            flag = 1;
            break;
        }
    }
    if xf.is_nan() || fx.is_nan() || fu.is_nan() {
        flag = 2;
    }
    Ok(ScalarMin {
        x: xf,
        fun: fx,
        nit: num,
        nfev: num,
        success: flag == 0,
    })
}

/// Brent's line minimisation as `_linesearch_powell` uses it: when no bracket is found the best of the three points tried is
/// returned.
pub(super) fn brent_recover(mut func: impl FnMut(f64) -> f64, tol: f64) -> (f64, f64) {
    match bracket_raw(&mut func, 0.0, 1.0, 110.0, 1000) {
        Err(BracketFailure::NoBracket(b)) => {
            let xs = [b.xa, b.xb, b.xc];
            let fs = [b.fa, b.fb, b.fc];
            if xs.iter().chain(fs.iter()).any(|v| v.is_nan()) {
                return (f64::NAN, f64::NAN);
            }
            let mut imin = 0;
            for i in 1..3 {
                if fs[i] < fs[imin] {
                    imin = i;
                }
            }
            (xs[imin], fs[imin])
        }
        Err(BracketFailure::Runtime(_)) => (f64::NAN, f64::NAN),
        Ok(b) => {
            let r = brent_from_bracket(&mut func, b, tol, 500);
            (r.x, r.fun)
        }
    }
}

/// `scipy.optimize.toms748(f, a, b, xtol, rtol, maxiter)`: a bracketing root finder. The port uses Brent's method, which finds the
/// same root to the same tolerances (with its own iteration and call counts).
///
/// # Errors
/// As [`brentq`].
pub fn toms748(
    f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<RootResults> {
    brentq(f, a, b, xtol, rtol, maxiter)
}
