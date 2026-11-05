//! The front-ends of `scipy.optimize`: `minimize`, `minimize_scalar`, `root_scalar` and `root`, dispatching on the method name to
//! the routines of this module with SciPy's rule for what `tol` sets in each.

use super::constrained::{ConstrainedOptions, Constraint, minimize_constrained};
use super::lsq::{RootResult, fsolve};
use super::minimize::{
    Bounds, DEFAULT_EPS, Gradient, GradientOptions, LbfgsbOptions, NelderMeadOptions,
    OptimizeResult, PowellOptions, bfgs, cg, lbfgsb, nelder_mead, powell,
};
use super::scalar::{
    Brack, RootResults, ScalarMin, bisect, brent, brenth, brentq, fminbound, golden, newton, ridder,
};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The method of [`minimize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinimizeMethod {
    /// `Nelder-Mead`.
    NelderMead,
    /// `Powell`.
    Powell,
    /// `CG`.
    Cg,
    /// `BFGS`.
    Bfgs,
    /// `L-BFGS-B`.
    Lbfgsb,
}

/// `scipy.optimize.minimize(fun, x0, method, jac, bounds, tol)` for the unconstrained and bound-constrained methods. `tol`, when
/// given, sets the tolerances the way SciPy does (`xatol` and `fatol` for Nelder-Mead, `xtol` and `ftol` for Powell, `gtol` for BFGS
/// and CG, `ftol` and `gtol` for L-BFGS-B). `CG` and `BFGS` ignore the bounds; the others use them.
///
/// # Errors
/// As the method called.
pub fn minimize(
    fun: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    method: MinimizeMethod,
    jac: Gradient<'_>,
    bounds: Option<Bounds>,
    tol: Option<f64>,
) -> Result<OptimizeResult> {
    match method {
        MinimizeMethod::NelderMead => {
            let mut o = NelderMeadOptions {
                bounds,
                ..NelderMeadOptions::default()
            };
            if let Some(t) = tol {
                o.xatol = t;
                o.fatol = t;
            }
            nelder_mead(fun, x0, &o)
        }
        MinimizeMethod::Powell => {
            let mut o = PowellOptions {
                bounds,
                ..PowellOptions::default()
            };
            if let Some(t) = tol {
                o.xtol = t;
                o.ftol = t;
            }
            powell(fun, x0, &o)
        }
        MinimizeMethod::Cg | MinimizeMethod::Bfgs => {
            let mut o = if method == MinimizeMethod::Cg {
                GradientOptions::cg()
            } else {
                GradientOptions::bfgs()
            };
            if let Some(t) = tol {
                o.gtol = t;
            }
            if method == MinimizeMethod::Cg {
                cg(fun, jac, x0, &o)
            } else {
                bfgs(fun, jac, x0, &o)
            }
        }
        MinimizeMethod::Lbfgsb => {
            let mut o = LbfgsbOptions {
                bounds,
                eps: DEFAULT_EPS,
                ..LbfgsbOptions::default()
            };
            if let Some(t) = tol {
                o.ftol = t;
                o.gtol = t;
            }
            lbfgsb(fun, jac, x0, &o)
        }
    }
}

/// `scipy.optimize.minimize` with constraints (equality and `>= 0` inequalities) and bounds: an augmented Lagrangian that finds the
/// minimiser SLSQP finds.
///
/// # Errors
/// As [`minimize_constrained`].
pub fn minimize_with_constraints(
    fun: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    constraints: &mut [Constraint<'_>],
    bounds: Option<Bounds>,
    tol: Option<f64>,
) -> Result<OptimizeResult> {
    let mut o = ConstrainedOptions {
        bounds,
        ..ConstrainedOptions::default()
    };
    if let Some(t) = tol {
        o.ctol = t;
    }
    minimize_constrained(fun, x0, constraints, &o)
}

/// The method of [`minimize_scalar`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarMethod {
    /// `brent`, from a bracket.
    Brent(Brack),
    /// `golden`, from a bracket.
    Golden(Brack),
    /// `bounded`, on an interval.
    Bounded(f64, f64),
}

/// `scipy.optimize.minimize_scalar(fun, bracket/bounds, method, tol)`.
///
/// # Errors
/// As the method called.
pub fn minimize_scalar(
    fun: impl FnMut(f64) -> f64,
    method: ScalarMethod,
    tol: Option<f64>,
) -> Result<ScalarMin> {
    match method {
        ScalarMethod::Brent(b) => brent(fun, b, tol.unwrap_or(1.48e-8), 500),
        ScalarMethod::Golden(b) => golden(fun, b, tol.unwrap_or(1.48e-8), 5000),
        ScalarMethod::Bounded(lo, hi) => fminbound(fun, lo, hi, tol.unwrap_or(1e-5), 500),
    }
}

/// The method of [`root_scalar`].
#[allow(missing_debug_implementations)]
pub enum RootMethod<'a> {
    /// `bisect` on a bracket.
    Bisect(f64, f64),
    /// `ridder` on a bracket.
    Ridder(f64, f64),
    /// `brentq` on a bracket.
    Brentq(f64, f64),
    /// `brenth` on a bracket.
    Brenth(f64, f64),
    /// `newton` from a starting point, with the derivative if given (the secant method otherwise).
    Newton(f64, Option<&'a mut dyn FnMut(f64) -> f64>),
    /// The secant method from two points.
    Secant(f64, f64),
}

/// `scipy.optimize.root_scalar(f, method, xtol, rtol, maxiter)`; the defaults are SciPy's (`xtol = 2e-12`, `rtol` four machine
/// epsilons, `maxiter = 100`).
///
/// # Errors
/// As the method called.
pub fn root_scalar(
    f: impl FnMut(f64) -> f64,
    method: RootMethod<'_>,
    xtol: Option<f64>,
    rtol: Option<f64>,
    maxiter: Option<usize>,
) -> Result<RootResults> {
    let (xtol_given, rtol_given, maxiter_given) = (xtol, rtol, maxiter);
    let (bx, br, bm) = (
        xtol.unwrap_or(2e-12),
        rtol.unwrap_or(8.881_784_197_001_252e-16),
        maxiter.unwrap_or(100),
    );
    let (xtol, rtol, maxiter) = (bx, br, bm);
    match method {
        RootMethod::Bisect(a, b) => bisect(f, a, b, xtol, rtol, maxiter),
        RootMethod::Ridder(a, b) => ridder(f, a, b, xtol, rtol, maxiter),
        RootMethod::Brentq(a, b) => brentq(f, a, b, xtol, rtol, maxiter),
        RootMethod::Brenth(a, b) => brenth(f, a, b, xtol, rtol, maxiter),
        RootMethod::Secant(x0, x1) => newton(
            f,
            x0,
            None,
            None,
            Some(x1),
            xtol_given.unwrap_or(1.48e-8),
            rtol_given.unwrap_or(0.0),
            maxiter_given.unwrap_or(50),
        ),
        RootMethod::Newton(x0, fprime) => newton(
            f,
            x0,
            fprime,
            None,
            None,
            xtol_given.unwrap_or(1.48e-8),
            rtol_given.unwrap_or(0.0),
            maxiter_given.unwrap_or(50),
        ),
    }
}

/// `scipy.optimize.root(fun, x0, method='hybr')`: a root of a system of as many equations as unknowns.
///
/// # Errors
/// As [`fsolve`].
pub fn root(
    fun: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    tol: Option<f64>,
) -> Result<RootResult> {
    if x0.is_empty() {
        return Err(value_error("x0 must not be empty"));
    }
    fsolve(fun, x0, None, tol.unwrap_or(1.49012e-8))
}
