//! The older `scipy.optimize` entry points: `fmin`, `fmin_powell`, `fmin_bfgs`, `fmin_cg`, `fmin_l_bfgs_b`, `approx_fprime`,
//! `check_grad`, `rosen_hess_prod`, `line_search`, `fixed_point` and `brute`.

use std::cell::Cell;

use super::constrained::{ConstrainedOptions, Constraint, ConstraintKind, minimize_constrained};
use super::function::Objective;
use super::linesearch::line_search_wolfe2;
use super::minimize::{
    Bounds, DEFAULT_EPS, Gradient, GradientOptions, LbfgsbOptions, NelderMeadOptions,
    OptimizeResult, PowellOptions, bfgs, cg, lbfgsb, nelder_mead, powell,
};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.optimize.fmin(func, x0, xtol, ftol, maxiter, maxfun)`: Nelder-Mead.
///
/// # Errors
/// As [`nelder_mead`].
pub fn fmin(
    func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    xtol: f64,
    ftol: f64,
    maxiter: Option<usize>,
    maxfun: Option<usize>,
) -> Result<OptimizeResult> {
    nelder_mead(
        func,
        x0,
        &NelderMeadOptions {
            maxiter,
            maxfev: maxfun,
            xatol: xtol,
            fatol: ftol,
            ..NelderMeadOptions::default()
        },
    )
}

/// `scipy.optimize.fmin_powell(func, x0, xtol, ftol, maxiter, maxfun)`.
///
/// # Errors
/// As [`powell`].
pub fn fmin_powell(
    func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    xtol: f64,
    ftol: f64,
    maxiter: Option<usize>,
    maxfun: Option<usize>,
) -> Result<OptimizeResult> {
    powell(
        func,
        x0,
        &PowellOptions {
            xtol,
            ftol,
            maxiter,
            maxfev: maxfun,
            ..PowellOptions::default()
        },
    )
}

/// `scipy.optimize.fmin_bfgs(f, x0, fprime, gtol, epsilon, maxiter)`.
///
/// # Errors
/// As [`bfgs`].
pub fn fmin_bfgs(
    f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    fprime: Gradient<'_>,
    gtol: f64,
    epsilon: f64,
    maxiter: Option<usize>,
) -> Result<OptimizeResult> {
    bfgs(
        f,
        fprime,
        x0,
        &GradientOptions {
            gtol,
            eps: epsilon,
            maxiter,
            ..GradientOptions::bfgs()
        },
    )
}

/// `scipy.optimize.fmin_cg(f, x0, fprime, gtol, epsilon, maxiter)`.
///
/// # Errors
/// As [`cg`].
pub fn fmin_cg(
    f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    fprime: Gradient<'_>,
    gtol: f64,
    epsilon: f64,
    maxiter: Option<usize>,
) -> Result<OptimizeResult> {
    cg(
        f,
        fprime,
        x0,
        &GradientOptions {
            gtol,
            eps: epsilon,
            maxiter,
            ..GradientOptions::cg()
        },
    )
}

/// `scipy.optimize.fmin_l_bfgs_b(func, x0, fprime, bounds, m, factr, pgtol, epsilon, maxfun, maxiter)`.
///
/// # Errors
/// As [`lbfgsb`].
#[allow(clippy::too_many_arguments)]
pub fn fmin_l_bfgs_b(
    func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    fprime: Gradient<'_>,
    bounds: Option<Bounds>,
    m: usize,
    factr: f64,
    pgtol: f64,
    epsilon: f64,
    maxfun: usize,
    maxiter: usize,
) -> Result<OptimizeResult> {
    lbfgsb(
        func,
        fprime,
        x0,
        &LbfgsbOptions {
            maxcor: m,
            ftol: factr * f64::EPSILON,
            gtol: pgtol,
            maxiter,
            maxfun,
            eps: epsilon,
            bounds,
        },
    )
}

/// `scipy.optimize.approx_fprime(xk, f, epsilon)`: the forward-difference gradient of a scalar function.
#[must_use]
pub fn approx_fprime(xk: &[f64], mut f: impl FnMut(&[f64]) -> f64, epsilon: f64) -> Vec<f64> {
    let f0 = f(xk);
    let mut x = xk.to_vec();
    (0..xk.len())
        .map(|i| {
            x[i] = xk[i] + epsilon;
            let fi = f(&x);
            x[i] = xk[i];
            (fi - f0) / epsilon
        })
        .collect()
}

/// `scipy.optimize.check_grad(func, grad, x0, epsilon)`: the 2-norm of the difference between `grad` and the forward-difference
/// gradient of `func`.
#[must_use]
pub fn check_grad(
    func: impl FnMut(&[f64]) -> f64,
    mut grad: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    epsilon: f64,
) -> f64 {
    let analytic = grad(x0);
    let numeric = approx_fprime(x0, func, epsilon);
    analytic
        .iter()
        .zip(&numeric)
        .map(|(a, n)| (a - n).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The default step of `approx_fprime` and `check_grad`.
pub const APPROX_EPSILON: f64 = DEFAULT_EPS;

/// `scipy.optimize.rosen_hess_prod(x, p)`: the product of the Hessian of the Rosenbrock function with `p`.
///
/// # Errors
/// `ValueError` unless `x` and `p` have the same length of at least two.
pub fn rosen_hess_prod(x: &[f64], p: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    if n < 2 || p.len() != n {
        return Err(value_error(
            "x and p must have the same length, at least two",
        ));
    }
    let mut hp = vec![0.0; n];
    hp[0] = (1200.0 * x[0] * x[0] - 400.0 * x[1] + 2.0) * p[0] - 400.0 * x[0] * p[1];
    for i in 1..n - 1 {
        hp[i] = -400.0 * x[i - 1] * p[i - 1]
            + (202.0 + 1200.0 * x[i] * x[i] - 400.0 * x[i + 1]) * p[i]
            - 400.0 * x[i] * p[i + 1];
    }
    hp[n - 1] = -400.0 * x[n - 2] * p[n - 2] + 200.0 * p[n - 1];
    Ok(hp)
}

/// The outcome of [`line_search`].
#[derive(Clone, Debug, PartialEq)]
pub struct LineSearchResult {
    /// The step, or `None` if the search did not converge.
    pub alpha: Option<f64>,
    /// The number of function evaluations.
    pub fc: usize,
    /// The number of gradient evaluations.
    pub gc: usize,
    /// The function value at the step.
    pub new_fval: Option<f64>,
    /// The function value at the start.
    pub old_fval: f64,
    /// The gradient at the step (SciPy documents this slot as the slope but returns the gradient vector).
    pub new_grad: Option<Vec<f64>>,
}

struct Counted<'a> {
    f: &'a mut dyn FnMut(&[f64]) -> f64,
    g: &'a mut dyn FnMut(&[f64]) -> Vec<f64>,
    fc: &'a Cell<usize>,
    gc: &'a Cell<usize>,
}

impl Objective for Counted<'_> {
    fn fun(&mut self, x: &[f64]) -> f64 {
        self.fc.set(self.fc.get() + 1);
        (self.f)(x)
    }

    fn grad(&mut self, x: &[f64]) -> Vec<f64> {
        self.gc.set(self.gc.get() + 1);
        (self.g)(x)
    }
}

/// `scipy.optimize.line_search(f, myfprime, xk, pk, gfk, old_fval, old_old_fval, c1, c2, amax)`: a step along `pk` that satisfies
/// the strong Wolfe conditions.
#[allow(clippy::too_many_arguments)]
pub fn line_search(
    mut f: impl FnMut(&[f64]) -> f64,
    mut myfprime: impl FnMut(&[f64]) -> Vec<f64>,
    xk: &[f64],
    pk: &[f64],
    gfk: Option<&[f64]>,
    old_fval: Option<f64>,
    old_old_fval: Option<f64>,
    c1: f64,
    c2: f64,
    amax: Option<f64>,
) -> LineSearchResult {
    let (fc, gc) = (Cell::new(0usize), Cell::new(0usize));
    let mut obj = Counted {
        f: &mut f,
        g: &mut myfprime,
        fc: &fc,
        gc: &gc,
    };
    // the starting gradient is not counted, as in SciPy
    let gfk = gfk.map_or_else(|| (obj.g)(xk), <[f64]>::to_vec);
    let phi0 = old_fval.unwrap_or_else(|| obj.fun(xk));
    let r = line_search_wolfe2(
        &mut obj,
        xk,
        pk,
        &gfk,
        phi0,
        old_old_fval,
        c1,
        c2,
        amax,
        None,
    );
    LineSearchResult {
        alpha: r.alpha,
        fc: fc.get(),
        gc: gc.get(),
        new_fval: r.alpha.map(|_| r.fval),
        old_fval: r.old_fval,
        new_grad: r.alpha.map(|_| r.grad.clone()),
    }
}

/// The method of [`fixed_point`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FixedPointMethod {
    /// Steffensen's method with Aitken's `del2` acceleration (the default).
    #[default]
    Del2,
    /// Plain iteration.
    Iteration,
}

/// `scipy.optimize.fixed_point(func, x0, xtol, maxiter, method)`: a point with `func(x) = x`.
///
/// # Errors
/// `RuntimeError` if it does not converge in `maxiter` iterations.
pub fn fixed_point(
    mut func: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    xtol: f64,
    maxiter: usize,
    method: FixedPointMethod,
) -> Result<Vec<f64>> {
    let mut p0 = x0.to_vec();
    let mut p = p0.clone();
    for _ in 0..maxiter {
        let p1 = func(&p0);
        p = if method == FixedPointMethod::Del2 {
            let p2 = func(&p1);
            (0..p0.len())
                .map(|i| {
                    let d = p2[i] - 2.0 * p1[i] + p0[i];
                    if d == 0.0 {
                        p2[i]
                    } else {
                        p0[i] - (p1[i] - p0[i]).powi(2) / d
                    }
                })
                .collect()
        } else {
            p1
        };
        let converged = p.iter().zip(&p0).all(|(a, b)| {
            let rel = if *b == 0.0 { *a } else { (a - b) / b };
            rel.abs() < xtol
        });
        if converged {
            return Ok(p);
        }
        p0.clone_from(&p);
    }
    Err(NumError::new(
        ErrorKind::Runtime,
        format!("Failed to converge after {maxiter} iterations, value is {p:?}"),
    ))
}

/// The result of [`brute`]: the minimiser and its value.
#[derive(Clone, Debug, PartialEq)]
pub struct BruteResult {
    /// The best point.
    pub x: Vec<f64>,
    /// The value there.
    pub fun: f64,
}

/// `scipy.optimize.brute(func, ranges, Ns, finish)`: the best point of a grid of `ns` points per range (end points included),
/// replaced by the Nelder-Mead result from it when `finish` is set (as SciPy does).
///
/// # Errors
/// `ValueError` for no ranges or fewer than two grid points.
pub fn brute(
    mut func: impl FnMut(&[f64]) -> f64,
    ranges: &[(f64, f64)],
    ns: usize,
    finish: bool,
) -> Result<BruteResult> {
    if ranges.is_empty() || ns < 2 {
        return Err(value_error(
            "need at least one range and two grid points per range",
        ));
    }
    // the grid of `numpy.mgrid`: `arange(N) * step + start`
    let axes: Vec<Vec<f64>> = ranges
        .iter()
        .map(|&(lo, hi)| {
            (0..ns)
                .map(|k| k as f64 * ((hi - lo) / (ns - 1) as f64) + lo)
                .collect()
        })
        .collect();
    let total = ns.pow(ranges.len() as u32);
    let (mut best, mut best_x) = (f64::INFINITY, vec![0.0; ranges.len()]);
    let mut x = vec![0.0; ranges.len()];
    for flat in 0..total {
        let mut rem = flat;
        for d in (0..ranges.len()).rev() {
            x[d] = axes[d][rem % ns];
            rem /= ns;
        }
        let v = func(&x);
        // `argmin` returns the first minimum; a NaN is smaller than everything
        if v < best || (v.is_nan() && !best.is_nan()) || flat == 0 {
            best = v;
            best_x.clone_from(&x);
        }
    }
    if finish {
        let r = nelder_mead(&mut func, &best_x, &NelderMeadOptions::default())?;
        return Ok(BruteResult { x: r.x, fun: r.fun });
    }
    Ok(BruteResult {
        x: best_x,
        fun: best,
    })
}

/// A scalar constraint function for [`fmin_slsqp`] and [`fmin_cobyla`].
pub type ScalarConstraint<'a> = Box<dyn FnMut(&[f64]) -> f64 + 'a>;

/// `scipy.optimize.fmin_ncg(f, x0, fprime, avextol, epsilon, maxiter)`: Newton-conjugate-gradient. The port reaches the same
/// minimiser by BFGS with the given gradient (the iterates differ).
///
/// # Errors
/// As [`bfgs`].
pub fn fmin_ncg(
    f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    fprime: Gradient<'_>,
    avextol: f64,
    epsilon: f64,
    maxiter: Option<usize>,
) -> Result<OptimizeResult> {
    bfgs(
        f,
        fprime,
        x0,
        &GradientOptions {
            gtol: avextol,
            eps: epsilon,
            maxiter,
            ..GradientOptions::bfgs()
        },
    )
}

/// `scipy.optimize.fmin_tnc(func, x0, fprime, bounds, epsilon, maxfun, pgtol)`: the truncated Newton method with bounds. The port
/// reaches the same minimiser with the projected L-BFGS of [`lbfgsb`].
///
/// # Errors
/// As [`lbfgsb`].
pub fn fmin_tnc(
    func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    fprime: Gradient<'_>,
    bounds: Option<Bounds>,
    epsilon: f64,
    maxfun: usize,
    pgtol: f64,
) -> Result<OptimizeResult> {
    lbfgsb(
        func,
        fprime,
        x0,
        &LbfgsbOptions {
            gtol: pgtol.max(1e-10),
            ftol: 1e-15,
            maxiter: 15_000,
            maxfun,
            eps: epsilon,
            bounds,
            ..LbfgsbOptions::default()
        },
    )
}

fn stack<'a>(funs: Vec<ScalarConstraint<'a>>, kind: ConstraintKind) -> Option<Constraint<'a>> {
    if funs.is_empty() {
        return None;
    }
    let mut funs = funs;
    Some(Constraint {
        fun: Box::new(move |x: &[f64]| funs.iter_mut().map(|f| f(x)).collect()),
        kind,
    })
}

/// `scipy.optimize.fmin_slsqp(func, x0, eqcons, ieqcons, bounds, ...)`: sequential least squares programming with scalar
/// equality constraints `eqcons(x) == 0` and inequality constraints `ieqcons(x) >= 0`. The port reaches the same minimiser with an
/// augmented Lagrangian.
///
/// # Errors
/// As [`minimize_constrained`].
pub fn fmin_slsqp<'a>(
    func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    eqcons: Vec<ScalarConstraint<'a>>,
    ieqcons: Vec<ScalarConstraint<'a>>,
    bounds: Option<Bounds>,
) -> Result<OptimizeResult> {
    let mut cons: Vec<Constraint<'a>> = Vec::new();
    cons.extend(stack(eqcons, ConstraintKind::Eq));
    cons.extend(stack(ieqcons, ConstraintKind::Ineq));
    minimize_constrained(
        func,
        x0,
        &mut cons,
        &ConstrainedOptions {
            bounds,
            ..ConstrainedOptions::default()
        },
    )
}

/// `scipy.optimize.fmin_cobyla(func, x0, cons)`: constrained minimisation with inequality constraints `cons(x) >= 0`. The port
/// reaches the same minimiser with an augmented Lagrangian.
///
/// # Errors
/// As [`minimize_constrained`].
pub fn fmin_cobyla<'a>(
    func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    cons: Vec<ScalarConstraint<'a>>,
) -> Result<OptimizeResult> {
    fmin_slsqp(func, x0, Vec::new(), cons, None)
}
