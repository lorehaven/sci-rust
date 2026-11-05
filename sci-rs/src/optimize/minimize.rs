//! Multivariate minimisation: `nelder_mead`, `powell`, `bfgs`, `cg` (ports of SciPy's routines, step for step) and `lbfgsb` (a
//! projected limited-memory quasi-Newton method that reaches the same minimiser; its iterates are not SciPy's).

use std::cell::Cell;

use super::function::{Objective, ScalarFunction};
use super::linesearch::{Extra, LineResult, line_search_wolfe1, line_search_wolfe2};
use super::scalar::{brent_recover, fminbound};
use crate::{ErrorKind, NumError, Result};

/// An analytic gradient.
pub type Gradient<'a> = Option<&'a mut dyn FnMut(&[f64]) -> Vec<f64>>;

/// The default step of the finite-difference gradient (`sqrt` of the machine epsilon).
pub const DEFAULT_EPS: f64 = 1.490_116_119_384_765_6e-8;

const MSG_SUCCESS: &str = "Optimization terminated successfully.";
const MSG_MAXFEV: &str = "Maximum number of function evaluations has been exceeded.";
const MSG_MAXITER: &str = "Maximum number of iterations has been exceeded.";
const MSG_PR_LOSS: &str = "Desired error not necessarily achieved due to precision loss.";
const MSG_NAN: &str = "NaN result encountered.";
const MSG_OUT_OF_BOUNDS: &str = "The result is outside of the provided bounds.";

/// The result of a minimisation (`scipy.optimize.OptimizeResult`).
#[derive(Clone, Debug)]
pub struct OptimizeResult {
    /// The solution.
    pub x: Vec<f64>,
    /// The value of the objective there.
    pub fun: f64,
    /// The gradient there (gradient methods).
    pub jac: Option<Vec<f64>>,
    /// The approximate inverse Hessian (BFGS).
    pub hess_inv: Option<Vec<Vec<f64>>>,
    /// The number of iterations.
    pub nit: usize,
    /// The number of evaluations of the objective.
    pub nfev: usize,
    /// The number of evaluations of the gradient.
    pub njev: usize,
    /// 0 on success; otherwise the reason (1 evaluation or iteration limit, 2 precision loss or iteration limit, 3 NaN, 4 bounds).
    pub status: i32,
    /// Whether the method succeeded.
    pub success: bool,
    /// Describes the status.
    pub message: String,
    /// The final simplex and its values (Nelder-Mead).
    pub final_simplex: Option<(Vec<Vec<f64>>, Vec<f64>)>,
}

impl OptimizeResult {
    fn new(x: Vec<f64>, fun: f64, status: i32, message: &str) -> Self {
        Self {
            x,
            fun,
            jac: None,
            hess_inv: None,
            nit: 0,
            nfev: 0,
            njev: 0,
            status,
            success: status == 0,
            message: message.to_string(),
            final_simplex: None,
        }
    }
}

/// Lower and upper bounds on the variables.
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    /// The lower bounds (`-inf` for none).
    pub lb: Vec<f64>,
    /// The upper bounds (`inf` for none).
    pub ub: Vec<f64>,
}

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m: f64, x| m.max(x.abs()))
}

// ---------------------------------------------------------------------------------------------------------------------
// Nelder-Mead

/// The options of [`nelder_mead`].
#[derive(Clone, Debug)]
pub struct NelderMeadOptions {
    /// Largest number of iterations (`200 N` by default).
    pub maxiter: Option<usize>,
    /// Largest number of function evaluations (`200 N` by default).
    pub maxfev: Option<usize>,
    /// Absolute error in `x` accepted for convergence (`1e-4`).
    pub xatol: f64,
    /// Absolute error in the function value accepted for convergence (`1e-4`).
    pub fatol: f64,
    /// Use parameters adapted to the dimension.
    pub adaptive: bool,
    /// The initial simplex, `N + 1` points.
    pub initial_simplex: Option<Vec<Vec<f64>>>,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for NelderMeadOptions {
    fn default() -> Self {
        Self {
            maxiter: None,
            maxfev: None,
            xatol: 1e-4,
            fatol: 1e-4,
            adaptive: false,
            initial_simplex: None,
            bounds: None,
        }
    }
}

fn clip_to(x: &mut [f64], b: &Option<Bounds>) {
    if let Some(b) = b {
        for (i, v) in x.iter_mut().enumerate() {
            *v = v.max(b.lb[i]).min(b.ub[i]);
        }
    }
}

fn argsort(v: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal));
    idx
}

/// `scipy.optimize.minimize(method='Nelder-Mead')`.
///
/// # Errors
/// `ValueError` for an initial simplex of the wrong shape or reversed bounds.
pub fn nelder_mead(
    mut func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    options: &NelderMeadOptions,
) -> Result<OptimizeResult> {
    let n0 = x0.len();
    let (rho, chi, psi, sigma) = if options.adaptive {
        let dim = n0 as f64;
        (
            1.0,
            1.0 + 2.0 / dim,
            0.75 - 1.0 / (2.0 * dim),
            1.0 - 1.0 / dim,
        )
    } else {
        (1.0, 2.0, 0.5, 0.5)
    };
    let (nonzdelt, zdelt) = (0.05, 0.000_25);
    if options
        .bounds
        .as_ref()
        .is_some_and(|b| b.lb.iter().zip(&b.ub).any(|(l, u)| l > u))
    {
        return Err(value_error(
            "Nelder Mead - one of the lower bounds is greater than an upper bound.",
        ));
    }
    let mut x0 = x0.to_vec();
    clip_to(&mut x0, &options.bounds);
    let mut sim: Vec<Vec<f64>> = match &options.initial_simplex {
        None => {
            let mut sim = vec![x0.clone()];
            for k in 0..n0 {
                let mut y = x0.clone();
                y[k] = if y[k] == 0.0 {
                    zdelt
                } else {
                    (1.0 + nonzdelt) * y[k]
                };
                sim.push(y);
            }
            sim
        }
        Some(s) => {
            if s.len() != s.first().map_or(0, Vec::len) + 1 {
                return Err(value_error(
                    "`initial_simplex` should be an array of shape (N+1,N)",
                ));
            }
            if n0 != s[0].len() {
                return Err(value_error(
                    "Size of `initial_simplex` is not consistent with `x0`",
                ));
            }
            s.clone()
        }
    };
    let n = sim[0].len();
    let (mut maxiter, mut maxfun) = (
        options.maxiter.map(|v| v as f64),
        options.maxfev.map(|v| v as f64),
    );
    match (maxiter, maxfun) {
        (None, None) => {
            maxiter = Some(n as f64 * 200.0);
            maxfun = Some(n as f64 * 200.0);
        }
        (None, Some(f)) => {
            maxiter = Some(if f.is_infinite() {
                n as f64 * 200.0
            } else {
                f64::INFINITY
            })
        }
        (Some(i), None) => {
            maxfun = Some(if i.is_infinite() {
                n as f64 * 200.0
            } else {
                f64::INFINITY
            })
        }
        _ => {}
    }
    let (maxiter, maxfun) = (
        maxiter.unwrap_or(f64::INFINITY),
        maxfun.unwrap_or(f64::INFINITY),
    );
    if let Some(b) = &options.bounds {
        for row in &mut sim {
            for (i, v) in row.iter_mut().enumerate() {
                if *v > b.ub[i] {
                    *v = 2.0 * b.ub[i] - *v;
                }
            }
            clip_to(row, &options.bounds);
        }
    }
    let fcalls = Cell::new(0usize);
    let mut eval = |x: &[f64]| -> Option<f64> {
        if fcalls.get() as f64 >= maxfun {
            return None;
        }
        fcalls.set(fcalls.get() + 1);
        Some(func(x))
    };
    let mut fsim = vec![f64::INFINITY; n + 1];
    for k in 0..=n {
        match eval(&sim[k]) {
            Some(v) => fsim[k] = v,
            None => break,
        }
    }
    let ind = argsort(&fsim);
    sim = ind.iter().map(|&i| sim[i].clone()).collect();
    fsim = ind.iter().map(|&i| fsim[i]).collect();
    let mut iterations = 1usize;
    while (fcalls.get() as f64) < maxfun && (iterations as f64) < maxiter {
        let small_x = sim[1..]
            .iter()
            .flat_map(|r| r.iter().zip(&sim[0]).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max);
        let small_f = fsim[1..]
            .iter()
            .map(|f| (fsim[0] - f).abs())
            .fold(0.0, f64::max);
        if small_x <= options.xatol && small_f <= options.fatol {
            break;
        }
        let step = (|| -> Option<()> {
            let mut xbar = vec![0.0; n];
            for row in &sim[..n] {
                for (a, b) in xbar.iter_mut().zip(row) {
                    *a += b;
                }
            }
            xbar.iter_mut().for_each(|v| *v /= n as f64);
            let last = sim[n].clone();
            let mut xr: Vec<f64> = (0..n)
                .map(|i| (1.0 + rho) * xbar[i] - rho * last[i])
                .collect();
            clip_to(&mut xr, &options.bounds);
            let fxr = eval(&xr)?;
            let mut doshrink = false;
            if fxr < fsim[0] {
                let mut xe: Vec<f64> = (0..n)
                    .map(|i| (1.0 + rho * chi) * xbar[i] - rho * chi * last[i])
                    .collect();
                clip_to(&mut xe, &options.bounds);
                let fxe = eval(&xe)?;
                if fxe < fxr {
                    sim[n] = xe;
                    fsim[n] = fxe;
                } else {
                    sim[n] = xr;
                    fsim[n] = fxr;
                }
            } else if fxr < fsim[n - 1] {
                sim[n] = xr;
                fsim[n] = fxr;
            } else {
                if fxr < fsim[n] {
                    let mut xc: Vec<f64> = (0..n)
                        .map(|i| (1.0 + psi * rho) * xbar[i] - psi * rho * last[i])
                        .collect();
                    clip_to(&mut xc, &options.bounds);
                    let fxc = eval(&xc)?;
                    if fxc <= fxr {
                        sim[n] = xc;
                        fsim[n] = fxc;
                    } else {
                        doshrink = true;
                    }
                } else {
                    let mut xcc: Vec<f64> = (0..n)
                        .map(|i| (1.0 - psi) * xbar[i] + psi * last[i])
                        .collect();
                    clip_to(&mut xcc, &options.bounds);
                    let fxcc = eval(&xcc)?;
                    if fxcc < fsim[n] {
                        sim[n] = xcc;
                        fsim[n] = fxcc;
                    } else {
                        doshrink = true;
                    }
                }
                if doshrink {
                    for j in 1..=n {
                        let base = sim[0].clone();
                        let mut row: Vec<f64> = (0..n)
                            .map(|i| base[i] + sigma * (sim[j][i] - base[i]))
                            .collect();
                        clip_to(&mut row, &options.bounds);
                        sim[j] = row;
                        fsim[j] = eval(&sim[j])?;
                    }
                }
            }
            iterations += 1;
            Some(())
        })();
        let _ = step;
        let ind = argsort(&fsim);
        sim = ind.iter().map(|&i| sim[i].clone()).collect();
        fsim = ind.iter().map(|&i| fsim[i]).collect();
    }
    let x = sim[0].clone();
    let fval = fsim.iter().copied().fold(f64::INFINITY, f64::min);
    let (warnflag, msg) = if fcalls.get() as f64 >= maxfun {
        (1, MSG_MAXFEV)
    } else if iterations as f64 >= maxiter {
        (2, MSG_MAXITER)
    } else {
        (0, MSG_SUCCESS)
    };
    let mut r = OptimizeResult::new(x, fval, warnflag, msg);
    r.nit = iterations;
    r.nfev = fcalls.get();
    r.final_simplex = Some((sim, fsim));
    Ok(r)
}

// ---------------------------------------------------------------------------------------------------------------------
// BFGS and conjugate gradients

/// The options of [`bfgs`] and [`cg`].
#[derive(Clone, Debug)]
pub struct GradientOptions {
    /// Terminate when the infinity norm of the gradient is below this (`1e-5`).
    pub gtol: f64,
    /// Step of the finite-difference gradient.
    pub eps: f64,
    /// Largest number of iterations (`200 N`).
    pub maxiter: Option<usize>,
    /// Relative tolerance on `x` (BFGS, `0`).
    pub xrtol: f64,
    /// Armijo constant (`1e-4`).
    pub c1: f64,
    /// Curvature constant (`0.9` for BFGS, `0.4` for CG).
    pub c2: f64,
    /// Initial approximation to the inverse Hessian (BFGS).
    pub hess_inv0: Option<Vec<Vec<f64>>>,
}

impl GradientOptions {
    /// The defaults of `method='BFGS'`.
    #[must_use]
    pub fn bfgs() -> Self {
        Self {
            gtol: 1e-5,
            eps: DEFAULT_EPS,
            maxiter: None,
            xrtol: 0.0,
            c1: 1e-4,
            c2: 0.9,
            hess_inv0: None,
        }
    }

    /// The defaults of `method='CG'`.
    #[must_use]
    pub fn cg() -> Self {
        Self {
            c2: 0.4,
            ..Self::bfgs()
        }
    }
}

/// `_line_search_wolfe12`: the first search, then the second if the first fails.
#[allow(clippy::too_many_arguments)]
fn line_search_wolfe12(
    obj: &mut dyn Objective,
    xk: &[f64],
    pk: &[f64],
    gfk: &[f64],
    old_fval: f64,
    old_old_fval: f64,
    c1: f64,
    c2: f64,
    mut extra: Extra<'_>,
) -> Option<LineResult> {
    let mut r = line_search_wolfe1(
        obj,
        xk,
        pk,
        gfk,
        old_fval,
        Some(old_old_fval),
        c1,
        c2,
        1e100,
        1e-100,
    );
    if let (Some(a), Some(c)) = (r.alpha, extra.as_mut()) {
        let xp1: Vec<f64> = xk.iter().zip(pk).map(|(x, p)| x + a * p).collect();
        if !c(a, &xp1, r.fval, &r.grad) {
            r.alpha = None;
        }
    }
    if r.alpha.is_none() {
        r = line_search_wolfe2(
            obj,
            xk,
            pk,
            gfk,
            old_fval,
            Some(old_old_fval),
            c1,
            c2,
            Some(1e100),
            extra,
        );
    }
    r.alpha.is_some().then_some(r)
}

/// `scipy.optimize.minimize(method='BFGS')`.
///
/// # Errors
/// `ValueError` for a non-positive-definite `hess_inv0`.
pub fn bfgs(
    mut fun: impl FnMut(&[f64]) -> f64,
    mut jac: Gradient<'_>,
    x0: &[f64],
    options: &GradientOptions,
) -> Result<OptimizeResult> {
    let n = x0.len();
    let maxiter = options.maxiter.unwrap_or(n * 200);
    let mut sf = ScalarFunction::new(&mut fun, jac.take(), options.eps, x0);
    let mut old_fval = sf.fun(x0);
    let mut gfk = sf.grad(x0);
    let mut k = 0usize;
    let ident: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let mut hk = options.hess_inv0.clone().unwrap_or_else(|| ident.clone());
    let mut old_old_fval = old_fval + norm2(&gfk) / 2.0;
    let mut xk = x0.to_vec();
    let mut warnflag = 0;
    let mut gnorm = norm_inf(&gfk);
    while gnorm > options.gtol && k < maxiter {
        let pk: Vec<f64> = hk.iter().map(|row| -dot(row, &gfk)).collect();
        let Some(ls) = line_search_wolfe12(
            &mut sf,
            &xk,
            &pk,
            &gfk,
            old_fval,
            old_old_fval,
            options.c1,
            options.c2,
            None,
        ) else {
            warnflag = 2;
            break;
        };
        let alpha_k = ls.alpha.unwrap_or(0.0);
        old_fval = ls.fval;
        old_old_fval = ls.old_fval;
        let sk: Vec<f64> = pk.iter().map(|p| alpha_k * p).collect();
        let xkp1: Vec<f64> = xk.iter().zip(&sk).map(|(x, s)| x + s).collect();
        xk = xkp1;
        let gfkp1 = if ls.grad.is_empty() {
            sf.grad(&xk)
        } else {
            ls.grad
        };
        let yk: Vec<f64> = gfkp1.iter().zip(&gfk).map(|(a, b)| a - b).collect();
        gfk = gfkp1;
        k += 1;
        gnorm = norm_inf(&gfk);
        if gnorm <= options.gtol {
            break;
        }
        if alpha_k * norm2(&pk) <= options.xrtol * (options.xrtol + norm2(&xk)) {
            break;
        }
        if !old_fval.is_finite() {
            warnflag = 2;
            break;
        }
        let rhok_inv = dot(&yk, &sk);
        let rhok = if rhok_inv == 0.0 {
            1000.0
        } else {
            1.0 / rhok_inv
        };
        // Hk = A1 Hk A2 + rhok sk sk', with A1 = I - rhok sk yk', A2 = I - rhok yk sk'
        let a1: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| ident[i][j] - sk[i] * yk[j] * rhok).collect())
            .collect();
        let a2: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| ident[i][j] - yk[i] * sk[j] * rhok).collect())
            .collect();
        let ha2: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (0..n).map(|l| hk[i][l] * a2[l][j]).sum())
                    .collect()
            })
            .collect();
        hk = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        (0..n).map(|l| a1[i][l] * ha2[l][j]).sum::<f64>() + rhok * sk[i] * sk[j]
                    })
                    .collect()
            })
            .collect();
    }
    let fval = old_fval;
    let (status, msg) = if warnflag == 2 {
        (2, MSG_PR_LOSS)
    } else if k >= maxiter {
        (1, MSG_MAXITER)
    } else if gnorm.is_nan() || fval.is_nan() || xk.iter().any(|v| v.is_nan()) {
        (3, MSG_NAN)
    } else {
        (0, MSG_SUCCESS)
    };
    let mut r = OptimizeResult::new(xk, fval, status, msg);
    r.jac = Some(gfk);
    r.hess_inv = Some(hk);
    r.nit = k;
    r.nfev = sf.nfev;
    r.njev = sf.ngev;
    Ok(r)
}

/// `scipy.optimize.minimize(method='CG')`: Polak-Ribiere conjugate gradients.
///
/// # Errors
/// None at present (kept as `Result` for symmetry with the other methods).
pub fn cg(
    mut fun: impl FnMut(&[f64]) -> f64,
    mut jac: Gradient<'_>,
    x0: &[f64],
    options: &GradientOptions,
) -> Result<OptimizeResult> {
    let n = x0.len();
    let maxiter = options.maxiter.unwrap_or(n * 200);
    let mut sf = ScalarFunction::new(&mut fun, jac.take(), options.eps, x0);
    let mut old_fval = sf.fun(x0);
    let mut gfk = sf.grad(x0);
    let mut k = 0usize;
    let mut xk = x0.to_vec();
    let mut old_old_fval = old_fval + norm2(&gfk) / 2.0;
    let mut warnflag = 0;
    let mut pk: Vec<f64> = gfk.iter().map(|g| -g).collect();
    let mut gnorm = norm_inf(&gfk);
    let sigma_3 = 0.01;
    while gnorm > options.gtol && k < maxiter {
        let deltak = dot(&gfk, &gfk);
        type Cached = (f64, Vec<f64>, Vec<f64>, Vec<f64>, f64);
        let mut cached: Option<Cached> = None;
        let (xk_c, pk_c, gfk_c) = (xk.clone(), pk.clone(), gfk.clone());
        let step = |alpha: f64, gfkp1: Vec<f64>| -> Cached {
            let xkp1: Vec<f64> = xk_c.iter().zip(&pk_c).map(|(x, p)| x + alpha * p).collect();
            let yk: Vec<f64> = gfkp1.iter().zip(&gfk_c).map(|(a, b)| a - b).collect();
            let beta_k = (dot(&yk, &gfkp1) / deltak).max(0.0);
            let pkp1: Vec<f64> = gfkp1
                .iter()
                .zip(&pk_c)
                .map(|(g, p)| -g + beta_k * p)
                .collect();
            let gn = norm_inf(&gfkp1);
            (alpha, xkp1, pkp1, gfkp1, gn)
        };
        let gtol = options.gtol;
        let mut descent = |alpha: f64, _x: &[f64], _f: f64, g: &[f64]| -> bool {
            let c = step(alpha, g.to_vec());
            let ok = c.4 <= gtol || dot(&c.2, &c.3) <= -sigma_3 * dot(&c.3, &c.3);
            cached = Some(c);
            ok
        };
        let Some(ls) = line_search_wolfe12(
            &mut sf,
            &xk,
            &pk,
            &gfk,
            old_fval,
            old_old_fval,
            options.c1,
            options.c2,
            Some(&mut descent),
        ) else {
            warnflag = 2;
            break;
        };
        let alpha_k = ls.alpha.unwrap_or(0.0);
        old_fval = ls.fval;
        old_old_fval = ls.old_fval;
        let next = match cached {
            Some(c) if c.0 == alpha_k => c,
            _ => {
                let g = if ls.grad.is_empty() {
                    sf.grad(&{
                        xk.iter()
                            .zip(&pk)
                            .map(|(x, p)| x + alpha_k * p)
                            .collect::<Vec<_>>()
                    })
                } else {
                    ls.grad
                };
                step(alpha_k, g)
            }
        };
        xk = next.1;
        pk = next.2;
        gfk = next.3;
        gnorm = next.4;
        k += 1;
    }
    let fval = old_fval;
    let (status, msg) = if warnflag == 2 {
        (2, MSG_PR_LOSS)
    } else if k >= maxiter {
        (1, MSG_MAXITER)
    } else if gnorm.is_nan() || fval.is_nan() || xk.iter().any(|v| v.is_nan()) {
        (3, MSG_NAN)
    } else {
        (0, MSG_SUCCESS)
    };
    let mut r = OptimizeResult::new(xk, fval, status, msg);
    r.jac = Some(gfk);
    r.nit = k;
    r.nfev = sf.nfev;
    r.njev = sf.ngev;
    Ok(r)
}

// ---------------------------------------------------------------------------------------------------------------------
// Powell

/// The options of [`powell`].
#[derive(Clone, Debug)]
pub struct PowellOptions {
    /// Relative error in the solution `x` (`1e-4`).
    pub xtol: f64,
    /// Relative error in the function value (`1e-4`).
    pub ftol: f64,
    /// Largest number of iterations (`1000 N`).
    pub maxiter: Option<usize>,
    /// Largest number of function evaluations (`1000 N`).
    pub maxfev: Option<usize>,
    /// The initial set of search directions (the identity).
    pub direc: Option<Vec<Vec<f64>>>,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for PowellOptions {
    fn default() -> Self {
        Self {
            xtol: 1e-4,
            ftol: 1e-4,
            maxiter: None,
            maxfev: None,
            direc: None,
            bounds: None,
        }
    }
}

fn line_for_search(x0: &[f64], alpha: &[f64], lb: &[f64], ub: &[f64]) -> (f64, f64) {
    let (mut lmin, mut lmax) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut any = false;
    for i in 0..x0.len() {
        if alpha[i] == 0.0 {
            continue;
        }
        any = true;
        let low = (lb[i] - x0[i]) / alpha[i];
        let high = (ub[i] - x0[i]) / alpha[i];
        let (mn, mx) = if alpha[i] > 0.0 {
            (low, high)
        } else {
            (high, low)
        };
        lmin = lmin.max(mn);
        lmax = lmax.min(mx);
    }
    if !any {
        return (f64::NAN, f64::NAN);
    }
    if lmax >= lmin {
        (lmin, lmax)
    } else {
        (0.0, 0.0)
    }
}

type Triple = (f64, Vec<f64>, Vec<f64>);

fn linesearch_powell(
    func: &mut dyn FnMut(&[f64]) -> f64,
    p: &[f64],
    xi: &[f64],
    tol: f64,
    bounds: &Option<Bounds>,
    fval: f64,
) -> Triple {
    let point = |a: f64| -> Vec<f64> { p.iter().zip(xi).map(|(p, x)| p + a * x).collect() };
    if xi.iter().all(|v| *v == 0.0) {
        return (fval, p.to_vec(), xi.to_vec());
    }
    let unbounded = |func: &mut dyn FnMut(&[f64]) -> f64| -> Triple {
        let (alpha_min, fret) = brent_recover(|a| func(&point(a)), tol);
        let step: Vec<f64> = xi.iter().map(|v| alpha_min * v).collect();
        let np: Vec<f64> = p.iter().zip(&step).map(|(a, b)| a + b).collect();
        (fret, np, step)
    };
    let Some(b) = bounds else {
        return unbounded(func);
    };
    let (lo, hi) = line_for_search(p, xi, &b.lb, &b.ub);
    if lo == f64::NEG_INFINITY && hi == f64::INFINITY {
        return unbounded(func);
    }
    let (res_x, res_f) = if lo.is_finite() && hi.is_finite() {
        let r = fminbound(|a| func(&point(a)), lo, hi, tol / 100.0, 500).unwrap_or(
            super::scalar::ScalarMin {
                x: 0.0,
                fun: f64::NAN,
                nit: 0,
                nfev: 0,
                success: false,
            },
        );
        (r.x, r.fun)
    } else {
        let r = fminbound(
            |a| func(&point(a.tan())),
            lo.atan(),
            hi.atan(),
            tol / 100.0,
            500,
        )
        .unwrap_or(super::scalar::ScalarMin {
            x: 0.0,
            fun: f64::NAN,
            nit: 0,
            nfev: 0,
            success: false,
        });
        (r.x.tan(), r.fun)
    };
    let step: Vec<f64> = xi.iter().map(|v| res_x * v).collect();
    let np: Vec<f64> = p.iter().zip(&step).map(|(a, b)| a + b).collect();
    (res_f, np, step)
}

/// `scipy.optimize.minimize(method='Powell')`.
///
/// # Errors
/// None at present.
pub fn powell(
    mut func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    options: &PowellOptions,
) -> Result<OptimizeResult> {
    let n = x0.len();
    let (mut maxiter, mut maxfun) = (
        options.maxiter.map(|v| v as f64),
        options.maxfev.map(|v| v as f64),
    );
    match (maxiter, maxfun) {
        (None, None) => {
            maxiter = Some(n as f64 * 1000.0);
            maxfun = Some(n as f64 * 1000.0);
        }
        (None, Some(f)) => {
            maxiter = Some(if f.is_infinite() {
                n as f64 * 1000.0
            } else {
                f64::INFINITY
            })
        }
        (Some(i), None) => {
            maxfun = Some(if i.is_infinite() {
                n as f64 * 1000.0
            } else {
                f64::INFINITY
            })
        }
        _ => {}
    }
    let (maxiter, maxfun) = (
        maxiter.unwrap_or(f64::INFINITY),
        maxfun.unwrap_or(f64::INFINITY),
    );
    let fcalls = Cell::new(0usize);
    let aborted = Cell::new(false);
    let mut wrapped = |x: &[f64]| -> f64 {
        if fcalls.get() as f64 >= maxfun {
            aborted.set(true);
            return f64::NAN;
        }
        fcalls.set(fcalls.get() + 1);
        func(x)
    };
    let mut direc: Vec<Vec<f64>> = options.direc.clone().unwrap_or_else(|| {
        (0..n)
            .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
            .collect()
    });
    let mut x = x0.to_vec();
    let mut fval = wrapped(&x);
    let mut x1 = x.clone();
    let mut iter = 0usize;
    loop {
        if aborted.get() {
            break;
        }
        let fx = fval;
        let mut bigind = 0usize;
        let mut delta = 0.0;
        for (i, direc1) in direc.clone().into_iter().enumerate() {
            let fx2 = fval;
            let (f, nx, _) = linesearch_powell(
                &mut wrapped,
                &x,
                &direc1,
                options.xtol * 100.0,
                &options.bounds,
                fval,
            );
            fval = f;
            x = nx;
            if aborted.get() {
                break;
            }
            if fx2 - fval > delta {
                delta = fx2 - fval;
                bigind = i;
            }
        }
        if aborted.get() {
            break;
        }
        iter += 1;
        let bnd = options.ftol * (fx.abs() + fval.abs()) + 1e-20;
        if 2.0 * (fx - fval) <= bnd {
            break;
        }
        if fcalls.get() as f64 >= maxfun {
            break;
        }
        if iter as f64 >= maxiter {
            break;
        }
        if fx.is_nan() && fval.is_nan() {
            break;
        }
        let mut direc1: Vec<f64> = x.iter().zip(&x1).map(|(a, b)| a - b).collect();
        x1 = x.clone();
        let lmax = match &options.bounds {
            None => 1.0,
            Some(b) => line_for_search(&x, &direc1, &b.lb, &b.ub).1,
        };
        let x2: Vec<f64> = x
            .iter()
            .zip(&direc1)
            .map(|(a, d)| a + lmax.min(1.0) * d)
            .collect();
        let fx2 = wrapped(&x2);
        if aborted.get() {
            break;
        }
        if fx > fx2 {
            let mut t = 2.0 * (fx + fx2 - 2.0 * fval);
            let temp = fx - fval - delta;
            t *= temp * temp;
            let temp = fx - fx2;
            t -= delta * temp * temp;
            if t < 0.0 {
                let (f, nx, d) = linesearch_powell(
                    &mut wrapped,
                    &x,
                    &direc1,
                    options.xtol * 100.0,
                    &options.bounds,
                    fval,
                );
                fval = f;
                x = nx;
                direc1 = d;
                if aborted.get() {
                    break;
                }
                if direc1.iter().any(|v| *v != 0.0) {
                    direc[bigind] = direc[n - 1].clone();
                    direc[n - 1] = direc1;
                }
            }
        }
    }
    let out_of_bounds = options
        .bounds
        .as_ref()
        .is_some_and(|b| (0..n).any(|i| b.lb[i] > x[i] || x[i] > b.ub[i]));
    let (warnflag, msg) = if out_of_bounds {
        (4, MSG_OUT_OF_BOUNDS)
    } else if fcalls.get() as f64 >= maxfun {
        (1, MSG_MAXFEV)
    } else if iter as f64 >= maxiter {
        (2, MSG_MAXITER)
    } else if fval.is_nan() || x.iter().any(|v| v.is_nan()) {
        (3, MSG_NAN)
    } else {
        (0, MSG_SUCCESS)
    };
    let mut r = OptimizeResult::new(x, fval, warnflag, msg);
    r.nit = iter;
    r.nfev = fcalls.get();
    Ok(r)
}

// ---------------------------------------------------------------------------------------------------------------------
// L-BFGS-B

/// The options of [`lbfgsb`].
#[derive(Clone, Debug)]
pub struct LbfgsbOptions {
    /// Number of corrections kept (`10`).
    pub maxcor: usize,
    /// Stop when `(f_k - f_{k+1}) / max(|f_k|, |f_{k+1}|, 1) <= ftol` (`2.22e-9`).
    pub ftol: f64,
    /// Stop when the largest component of the projected gradient is below this (`1e-5`).
    pub gtol: f64,
    /// Largest number of iterations (`15000`).
    pub maxiter: usize,
    /// Largest number of function evaluations (`15000`).
    pub maxfun: usize,
    /// Step of the finite-difference gradient.
    pub eps: f64,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for LbfgsbOptions {
    fn default() -> Self {
        Self {
            maxcor: 10,
            ftol: 2.220_446_049_250_313e-9,
            gtol: 1e-5,
            maxiter: 15000,
            maxfun: 15000,
            eps: 1e-8,
            bounds: None,
        }
    }
}

/// `scipy.optimize.minimize(method='L-BFGS-B')`: limited-memory BFGS with bounds, by projection. It converges to the same
/// minimiser as SciPy's code to the accuracy of its tolerances; the iterates differ.
///
/// # Errors
/// `ValueError` for reversed bounds.
pub fn lbfgsb(
    mut fun: impl FnMut(&[f64]) -> f64,
    mut jac: Gradient<'_>,
    x0: &[f64],
    options: &LbfgsbOptions,
) -> Result<OptimizeResult> {
    let n = x0.len();
    let (lb, ub) = match &options.bounds {
        Some(b) => {
            if b.lb.iter().zip(&b.ub).any(|(l, u)| l > u) {
                return Err(value_error(
                    "LBFGSB - one of the lower bounds is greater than an upper bound.",
                ));
            }
            (b.lb.clone(), b.ub.clone())
        }
        None => (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]),
    };
    let project = |x: &[f64]| -> Vec<f64> { (0..n).map(|i| x[i].max(lb[i]).min(ub[i])).collect() };
    let mut sf = ScalarFunction::new(&mut fun, jac.take(), options.eps, &project(x0));
    let mut x = project(x0);
    let mut f = sf.fun(&x);
    let mut g = sf.grad(&x);
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut nit = 0usize;
    let (mut status, mut message) = (
        0,
        "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL".to_string(),
    );
    let proj_grad_norm = |x: &[f64], g: &[f64]| -> f64 {
        (0..n)
            .map(|i| (x[i] - (x[i] - g[i]).max(lb[i]).min(ub[i])).abs())
            .fold(0.0, f64::max)
    };
    loop {
        if proj_grad_norm(&x, &g) <= options.gtol {
            break;
        }
        if nit >= options.maxiter {
            status = 1;
            message = "STOP: TOTAL NO. of ITERATIONS REACHED LIMIT".to_string();
            break;
        }
        if sf.nfev >= options.maxfun {
            status = 1;
            message = "STOP: TOTAL NO. of f AND g EVALUATIONS EXCEEDS LIMIT".to_string();
            break;
        }
        // free variables: not at a bound with the gradient pushing outward
        let free: Vec<bool> = (0..n)
            .map(|i| !((x[i] <= lb[i] && g[i] > 0.0) || (x[i] >= ub[i] && g[i] < 0.0)))
            .collect();
        let gf: Vec<f64> = (0..n).map(|i| if free[i] { g[i] } else { 0.0 }).collect();
        // two-loop recursion on the free variables
        let mut q = gf.clone();
        let m = s_hist.len();
        let mut alphas = vec![0.0; m];
        let rhos: Vec<f64> = (0..m).map(|i| 1.0 / dot(&y_hist[i], &s_hist[i])).collect();
        for i in (0..m).rev() {
            let sf_ = mask(&s_hist[i], &free);
            alphas[i] = rhos[i] * dot(&sf_, &q);
            let yf = mask(&y_hist[i], &free);
            for (qv, yv) in q.iter_mut().zip(&yf) {
                *qv -= alphas[i] * yv;
            }
        }
        let gamma = if m > 0 {
            dot(&s_hist[m - 1], &y_hist[m - 1]) / dot(&y_hist[m - 1], &y_hist[m - 1])
        } else {
            1.0
        };
        q.iter_mut().for_each(|v| *v *= gamma);
        for i in 0..m {
            let yf = mask(&y_hist[i], &free);
            let beta = rhos[i] * dot(&yf, &q);
            let sf_ = mask(&s_hist[i], &free);
            for (qv, sv) in q.iter_mut().zip(&sf_) {
                *qv += sv * (alphas[i] - beta);
            }
        }
        let mut d: Vec<f64> = q.iter().map(|v| -v).collect();
        if dot(&d, &gf) >= 0.0 {
            d = gf.iter().map(|v| -v).collect();
            s_hist.clear();
            y_hist.clear();
        }
        // backtracking along the projected path
        let mut t = if nit == 0 && m == 0 {
            (1.0 / norm2(&d).max(1e-300)).min(1.0)
        } else {
            1.0
        };
        let mut accepted = None;
        for _ in 0..40 {
            let trial = project(&(0..n).map(|i| x[i] + t * d[i]).collect::<Vec<_>>());
            let ft = sf.fun(&trial);
            let decrease: f64 = (0..n).map(|i| g[i] * (trial[i] - x[i])).sum();
            if ft.is_finite() && ft <= f + 1e-4 * decrease {
                accepted = Some((trial, ft));
                break;
            }
            t *= 0.5;
        }
        let Some((xn, fnew)) = accepted else {
            status = 2;
            message = "ABNORMAL: LINE SEARCH FAILED".to_string();
            break;
        };
        let gn = sf.grad(&xn);
        let s: Vec<f64> = (0..n).map(|i| xn[i] - x[i]).collect();
        let y: Vec<f64> = (0..n).map(|i| gn[i] - g[i]).collect();
        if dot(&s, &y) > 2.2e-16 * dot(&y, &y) {
            if s_hist.len() == options.maxcor {
                s_hist.remove(0);
                y_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
        }
        let reduction = f - fnew;
        x = xn;
        g = gn;
        let fold = f;
        f = fnew;
        nit += 1;
        if reduction <= options.ftol * fold.abs().max(f.abs()).max(1.0) {
            message = "CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH".to_string();
            break;
        }
    }
    let mut r = OptimizeResult::new(x, f, status, &message);
    r.jac = Some(g);
    r.nit = nit;
    r.nfev = sf.nfev;
    r.njev = sf.ngev;
    Ok(r)
}

fn mask(v: &[f64], free: &[bool]) -> Vec<f64> {
    v.iter()
        .zip(free)
        .map(|(a, f)| if *f { *a } else { 0.0 })
        .collect()
}
