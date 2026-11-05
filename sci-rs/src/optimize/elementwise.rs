//! `scipy.optimize.elementwise` for one scalar problem: `bracket_root`, `bracket_minimum` (the same expanding searches, step for
//! step), and `find_root`, `find_minimum` (which reach the same solution with Brent's methods).

use super::scalar::{Brack, brent, brentq};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The status codes: 0 converged, -1 the limits were reached (or a missing sign change), -2 `maxiter` reached, -3 a non-finite
/// value, -5 an invalid input bracket, 2 stopped because the other side's search had found a bracket.
pub type Status = i32;

/// The result of [`bracket_root`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BracketRoot {
    /// The bracket `(xl, xr)`.
    pub bracket: (f64, f64),
    /// The function values at the bracket.
    pub f_bracket: (f64, f64),
    /// The number of iterations.
    pub nit: usize,
    /// The number of function evaluations.
    pub nfev: usize,
    /// The status.
    pub status: Status,
    /// Whether a bracket was found.
    pub success: bool,
}

#[derive(Clone, Copy)]
struct Side {
    x: f64,
    f: f64,
    x_last: f64,
    f_last: f64,
    x0: f64,
    limit: f64,
    d: f64,
    factor: f64,
    nit: usize,
    nfev: usize,
    status: Status,
    active: bool,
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

/// `scipy.optimize.elementwise.bracket_root(f, xl0, xr0, xmin, xmax, factor, maxiter)`: expands outward from `[xl0, xr0]` until the
/// function changes sign.
///
/// # Errors
/// `ValueError` for `factor <= 1`.
pub fn bracket_root(
    mut f: impl FnMut(f64) -> f64,
    xl0: f64,
    xr0: Option<f64>,
    xmin: Option<f64>,
    xmax: Option<f64>,
    factor: Option<f64>,
    maxiter: usize,
) -> Result<BracketRoot> {
    let factor = factor.unwrap_or(2.0);
    if factor <= 1.0 {
        return Err(value_error(
            "All elements of `factor` must be greater than 1.",
        ));
    }
    let (xmin, xmax) = (
        xmin.unwrap_or(f64::NEG_INFINITY),
        xmax.unwrap_or(f64::INFINITY),
    );
    let xr0 = xr0.unwrap_or_else(|| xl0 + ((xmax - xl0) / 8.0).min(1.0));
    let (fl0, fr0) = (f(xl0), f(xr0));
    let invalid = !(xmin <= xl0 && xl0 < xr0 && xr0 <= xmax);
    let status0 = if invalid { -5 } else { 1 };
    let mk = |x: f64, fx: f64, other: f64, f_other: f64, limit: f64| {
        let d = if limit.is_infinite() {
            x - other
        } else {
            limit - x
        };
        Side {
            x,
            f: fx,
            x_last: other,
            f_last: f_other,
            x0: other,
            limit,
            d,
            factor,
            nit: 0,
            nfev: 1,
            status: status0,
            active: true,
        }
    };
    let mut sides = [mk(xl0, fl0, xr0, fr0, xmin), mk(xr0, fr0, xl0, fl0, xmax)];
    let mut nit = 0usize;
    let check = |sides: &mut [Side; 2], nit: usize| {
        let mut stop = [false; 2];
        for (i, s) in sides.iter_mut().enumerate() {
            if !s.active {
                stop[i] = true;
                continue;
            }
            if s.status == -5 {
                stop[i] = true;
            }
        }
        let mut found = [false; 2];
        for (i, s) in sides.iter_mut().enumerate() {
            if !s.active || stop[i] {
                continue;
            }
            let (sf, sl) = (sign(s.f), sign(s.f_last));
            if sl == -sf || sl == 0.0 || sf == 0.0 {
                s.status = 0;
                stop[i] = true;
                found[i] = true;
            }
        }
        // the other side of a bracket that was found stops too, if it is still running and was not stopped now
        for i in 0..2 {
            if found[i] && sides[1 - i].active && !stop[1 - i] {
                sides[1 - i].status = 2;
                stop[1 - i] = true;
            }
        }
        for (i, s) in sides.iter_mut().enumerate() {
            if !s.active || stop[i] {
                continue;
            }
            if s.x == s.limit {
                s.status = -1;
                stop[i] = true;
            } else if !(s.x.is_finite() && s.f.is_finite()) {
                s.status = -3;
                stop[i] = true;
            }
        }
        for (i, s) in sides.iter_mut().enumerate() {
            if s.active && stop[i] {
                s.active = false;
                s.nit = nit;
            }
        }
    };
    check(&mut sides, 0);
    while nit < maxiter && sides.iter().any(|s| s.active) {
        for s in sides.iter_mut().filter(|s| s.active) {
            let x = if s.limit.is_infinite() {
                s.d *= s.factor;
                s.x0 + s.d
            } else {
                s.d /= s.factor;
                s.limit - s.d
            };
            let fx = f(x);
            s.x_last = s.x;
            s.f_last = s.f;
            s.x = x;
            s.f = fx;
            s.nfev += 1;
        }
        nit += 1;
        check(&mut sides, nit);
    }
    for s in sides.iter_mut().filter(|s| s.active) {
        s.status = -2;
        s.nit = nit;
        s.active = false;
    }
    let [a, b] = sides;
    let (xal, xar, xbl, xbr) = (a.x, a.x_last, b.x_last, b.x);
    let (fal, far, fbl, fbr) = (a.f, a.f_last, b.f_last, b.f);
    let (mut xl, mut fl, mut xr, mut fr) = (xal, fal, xbr, fbr);
    let (sa, sb) = (a.status, b.status);
    let (da, db) = (xar - xal, xbr - xbl);
    if (da <= db && sa == 0) || (sa == 0 && sb != 0) {
        xr = xar;
        fr = far;
    }
    if (db <= da && sb == 0) || (sb == 0 && sa != 0) {
        xl = xbl;
        fl = fbl;
    }
    let status = if sa == 0 { sa } else { sb };
    Ok(BracketRoot {
        bracket: (xl, xr),
        f_bracket: (fl, fr),
        nit: a.nit.max(b.nit),
        nfev: a.nfev + b.nfev,
        status,
        success: status == 0,
    })
}

/// The result of [`bracket_minimum`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BracketMinimum {
    /// The bracket `(xl, xm, xr)`.
    pub bracket: (f64, f64, f64),
    /// The function values at the bracket.
    pub f_bracket: (f64, f64, f64),
    /// The number of iterations.
    pub nit: usize,
    /// The number of function evaluations.
    pub nfev: usize,
    /// The status.
    pub status: Status,
    /// Whether a bracket was found.
    pub success: bool,
}

/// `scipy.optimize.elementwise.bracket_minimum(f, xm0, xl0, xr0, xmin, xmax, factor, maxiter)`: marches downhill from `xm0` until
/// the function turns up again.
///
/// # Errors
/// `ValueError` for `factor <= 1`.
#[allow(clippy::too_many_arguments)]
pub fn bracket_minimum(
    mut f: impl FnMut(f64) -> f64,
    xm0: f64,
    xl0: Option<f64>,
    xr0: Option<f64>,
    xmin: Option<f64>,
    xmax: Option<f64>,
    factor: Option<f64>,
    maxiter: usize,
) -> Result<BracketMinimum> {
    let mut factor = factor.unwrap_or(2.0);
    if factor <= 1.0 {
        return Err(value_error(
            "All elements of `factor` must be greater than 1.",
        ));
    }
    let (xmin, xmax) = (
        xmin.unwrap_or(f64::NEG_INFINITY),
        xmax.unwrap_or(f64::INFINITY),
    );
    let mut xl = xl0.unwrap_or_else(|| xm0 - ((xm0 - xmin) / 16.0).min(0.5));
    let mut xr = xr0.unwrap_or_else(|| xm0 + ((xmax - xm0) / 16.0).min(0.5));
    let (mut fl, fm0, mut fr) = (f(xl), f(xm0), f(xr));
    let invalid = !(xmin <= xl && xl < xm0 && xm0 < xr && xr <= xmax);
    if fl < fr {
        std::mem::swap(&mut xl, &mut xr);
        std::mem::swap(&mut fl, &mut fr);
    }
    let swapped = xl > xr;
    let limit = if swapped { xmin } else { xmax };
    let limited = limit.is_finite();
    let mut step = if limited { limit - xr } else { xr - xm0 };
    if limited {
        factor = 1.0 / factor;
    }
    let xr_initial = xr;
    let (mut xm, mut fm) = (xm0, fm0);
    let mut status: Status = if invalid { -5 } else { 1 };
    let (mut nit, mut nfev) = (0usize, 3usize);
    let terminate =
        |xl: f64, xm: f64, xr: f64, fl: f64, fm: f64, fr: f64, status: &mut Status| -> bool {
            if *status == -5 {
                return true;
            }
            let _ = xl;
            let _ = xm;
            if (fl >= fm && fr > fm) || (fl > fm && fr >= fm) {
                *status = 0;
                return true;
            }
            if xr == limit {
                *status = -1;
                return true;
            }
            if !(xr.is_finite() && fr.is_finite()) {
                *status = -3;
                return true;
            }
            false
        };
    let mut done = terminate(xl, xm, xr, fl, fm, fr, &mut status);
    while !done && nit < maxiter {
        step *= factor;
        let mut x = if limited {
            limit - step
        } else {
            xr_initial + step
        };
        if limited && x == xr {
            x = limit;
        }
        let fx = f(x);
        (xl, xm, xr) = (xm, xr, x);
        (fl, fm, fr) = (fm, fr, fx);
        nfev += 1;
        nit += 1;
        done = terminate(xl, xm, xr, fl, fm, fr, &mut status);
    }
    if !done {
        status = -2;
    }
    if xl > xr {
        std::mem::swap(&mut xl, &mut xr);
        std::mem::swap(&mut fl, &mut fr);
    }
    Ok(BracketMinimum {
        bracket: (xl, xm, xr),
        f_bracket: (fl, fm, fr),
        nit,
        nfev,
        status,
        success: status == 0,
    })
}

/// The result of [`find_root`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FindRoot {
    /// The root.
    pub x: f64,
    /// The function value there.
    pub f_x: f64,
    /// The final bracket.
    pub bracket: (f64, f64),
    /// The status (0 on success).
    pub status: Status,
    /// Whether a root was found.
    pub success: bool,
}

/// `scipy.optimize.elementwise.find_root(f, init)`: a root from the bracket `init = (xl, xr)`. The port uses Brent's method, which
/// finds the same root.
///
/// # Errors
/// As [`brentq`].
pub fn find_root(mut f: impl FnMut(f64) -> f64, init: (f64, f64)) -> Result<FindRoot> {
    let (a, b) = init;
    let (fa, fb) = (f(a), f(b));
    if sign(fa) * sign(fb) > 0.0 {
        return Ok(FindRoot {
            x: f64::NAN,
            f_x: f64::NAN,
            bracket: (a, b),
            status: -1,
            success: false,
        });
    }
    let r = brentq(&mut f, a, b, 1e-300, 4.0 * f64::EPSILON, 500)?;
    let fx = f(r.root);
    Ok(FindRoot {
        x: r.root,
        f_x: fx,
        bracket: (a.min(b), a.max(b)),
        status: 0,
        success: true,
    })
}

/// The result of [`find_minimum`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FindMinimum {
    /// The minimiser.
    pub x: f64,
    /// The function value there.
    pub f_x: f64,
    /// The status (0 on success).
    pub status: Status,
    /// Whether a minimum was found.
    pub success: bool,
}

/// `scipy.optimize.elementwise.find_minimum(f, init)`: a local minimum from the bracket `init = (xl, xm, xr)` (see
/// [`bracket_minimum`]). The port uses Brent's method.
///
/// # Errors
/// As [`brent`].
pub fn find_minimum(mut f: impl FnMut(f64) -> f64, init: (f64, f64, f64)) -> Result<FindMinimum> {
    let r = brent(&mut f, Brack::Triple(init.0, init.1, init.2), 1e-14, 500)?;
    Ok(FindMinimum {
        x: r.x,
        f_x: r.fun,
        status: 0,
        success: true,
    })
}
