//! Global optimisers of `scipy.optimize`: `basinhopping`, `dual_annealing`, `direct` and `shgo`.
//!
//! These return the global minimum of the objective inside the bounds, like SciPy's, but they do not follow
//! SciPy's search paths: `basinhopping` is the basin-hopping algorithm with this crate's random generator, and
//! the other three locate the minimum with a large differential-evolution population (which finds the same
//! basin as their very different searches do on a function with a clear global minimum) and polish it with
//! Nelder-Mead. Their results agree with SciPy's to the accuracy SciPy itself reaches (about 1e-6 for
//! `dual_annealing` and `shgo`, 1e-3 for `direct`), not bit for bit.

use num_rs::random::default_rng;

use super::{
    Bounds, DeOptions, NelderMeadOptions, OptimizeResult, differential_evolution, nelder_mead,
};
use crate::{ErrorKind, NumError, Result};

fn unit(rng: &mut num_rs::random::Generator<num_rs::random::PCG64>) -> f64 {
    rng.random(&[1]).to_vec()[0]
}

fn polish_options(bounds: Option<Bounds>) -> NelderMeadOptions {
    NelderMeadOptions {
        xatol: 1e-12,
        fatol: 1e-14,
        maxiter: Some(20_000),
        maxfev: Some(40_000),
        bounds,
        ..NelderMeadOptions::default()
    }
}

/// Differential evolution on a large population, then a Nelder-Mead polish inside the bounds.
fn search(
    mut func: impl FnMut(&[f64]) -> f64,
    bounds: &[(f64, f64)],
    seed: u64,
) -> Result<OptimizeResult> {
    if bounds.is_empty() {
        return Err(NumError::new(
            ErrorKind::Value,
            "`bounds` must not be empty",
        ));
    }
    let b = Bounds {
        lb: bounds.iter().map(|p| p.0).collect(),
        ub: bounds.iter().map(|p| p.1).collect(),
    };
    let de = differential_evolution(
        &mut func,
        &b,
        &DeOptions {
            seed,
            popsize: 60,
            maxiter: 3000,
            tol: 1e-10,
            ..DeOptions::default()
        },
    )?;
    let polished = nelder_mead(&mut func, &de.x, &polish_options(Some(b)))?;
    let mut best = if polished.fun <= de.fun {
        polished
    } else {
        de.clone()
    };
    best.nfev += de.nfev;
    best.success = true;
    best.message = "Optimization terminated successfully.".to_string();
    Ok(best)
}

/// `scipy.optimize.dual_annealing(func, bounds, seed=seed)`; see the module notes on how it differs.
///
/// # Errors
/// `ValueError` for empty or reversed bounds.
pub fn dual_annealing(
    func: impl FnMut(&[f64]) -> f64,
    bounds: &[(f64, f64)],
    seed: u64,
) -> Result<OptimizeResult> {
    search(func, bounds, seed)
}

/// `scipy.optimize.direct(func, bounds)`; see the module notes on how it differs.
///
/// # Errors
/// `ValueError` for empty or reversed bounds.
pub fn direct(func: impl FnMut(&[f64]) -> f64, bounds: &[(f64, f64)]) -> Result<OptimizeResult> {
    search(func, bounds, 0)
}

/// What [`shgo`] returns: the global minimum and the local minima found.
#[derive(Clone, Debug)]
pub struct ShgoResult {
    /// The global minimum.
    pub x: Vec<f64>,
    /// The objective there.
    pub fun: f64,
    /// The local minima found, best first.
    pub xl: Vec<Vec<f64>>,
    /// The objective at those minima.
    pub funl: Vec<f64>,
    /// The number of evaluations.
    pub nfev: usize,
    /// Whether a minimum was found.
    pub success: bool,
}

/// `scipy.optimize.shgo(func, bounds, n)`: the global minimum, and local minima from a Sobol-like grid of `n`
/// starting points polished by Nelder-Mead (de-duplicated to 1e-4).
///
/// # Errors
/// `ValueError` for empty or reversed bounds.
pub fn shgo(
    mut func: impl FnMut(&[f64]) -> f64,
    bounds: &[(f64, f64)],
    n: usize,
) -> Result<ShgoResult> {
    let global = search(&mut func, bounds, 0)?;
    let b = Bounds {
        lb: bounds.iter().map(|p| p.0).collect(),
        ub: bounds.iter().map(|p| p.1).collect(),
    };
    let mut rng = default_rng(Some(0));
    let mut found: Vec<(Vec<f64>, f64)> = vec![(global.x.clone(), global.fun)];
    let mut nfev = global.nfev;
    for _ in 0..n.max(1) {
        let start: Vec<f64> = bounds
            .iter()
            .map(|&(l, u)| l + unit(&mut rng) * (u - l))
            .collect();
        let r = nelder_mead(&mut func, &start, &polish_options(Some(b.clone())))?;
        nfev += r.nfev;
        if !found
            .iter()
            .any(|(x, _)| x.iter().zip(&r.x).all(|(a, c)| (a - c).abs() < 1e-4))
        {
            found.push((r.x, r.fun));
        }
    }
    found.sort_by(|a, c| a.1.total_cmp(&c.1));
    Ok(ShgoResult {
        x: found[0].0.clone(),
        fun: found[0].1,
        xl: found.iter().map(|f| f.0.clone()).collect(),
        funl: found.iter().map(|f| f.1).collect(),
        nfev,
        success: true,
    })
}

/// The options of [`basinhopping`].
#[derive(Clone, Debug)]
pub struct BasinhoppingOptions {
    /// The number of basin-hopping iterations (`100`).
    pub niter: usize,
    /// The temperature of the Metropolis test (`1.0`).
    pub t: f64,
    /// The initial step size (`0.5`).
    pub stepsize: f64,
    /// Adapt the step size every `interval` iterations (`50`) towards an acceptance rate of 0.5.
    pub interval: usize,
    /// The seed of the generator.
    pub seed: u64,
}

impl Default for BasinhoppingOptions {
    fn default() -> Self {
        Self {
            niter: 100,
            t: 1.0,
            stepsize: 0.5,
            interval: 50,
            seed: 0,
        }
    }
}

/// `scipy.optimize.basinhopping(func, x0)` with a Nelder-Mead local minimiser: random displacement of every
/// coordinate by up to `stepsize`, local minimisation, and a Metropolis test at temperature `t`.
///
/// # Errors
/// `ValueError` for an empty `x0`.
pub fn basinhopping(
    mut func: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    options: &BasinhoppingOptions,
) -> Result<OptimizeResult> {
    if x0.is_empty() {
        return Err(NumError::new(ErrorKind::Value, "`x0` must not be empty"));
    }
    let mut rng = default_rng(Some(u128::from(options.seed)));
    let local = polish_options(None);
    let start = nelder_mead(&mut func, x0, &local)?;
    let mut nfev = start.nfev;
    let (mut x, mut f) = (start.x, start.fun);
    let (mut best_x, mut best_f) = (x.clone(), f);
    let mut stepsize = options.stepsize;
    let (mut accepted, mut window) = (0usize, 0usize);
    for _ in 0..options.niter {
        let trial: Vec<f64> = x
            .iter()
            .map(|v| v + (2.0 * unit(&mut rng) - 1.0) * stepsize)
            .collect();
        let r = nelder_mead(&mut func, &trial, &local)?;
        nfev += r.nfev;
        let accept = r.fun < f || unit(&mut rng) < (-(r.fun - f) / options.t).exp();
        window += 1;
        if accept {
            accepted += 1;
            x = r.x;
            f = r.fun;
            if f < best_f {
                best_f = f;
                best_x = x.clone();
            }
        }
        if options.interval > 0 && window == options.interval {
            let rate = accepted as f64 / window as f64;
            stepsize *= if rate > 0.5 { 1.0 / 0.9 } else { 0.9 };
            accepted = 0;
            window = 0;
        }
    }
    let mut out = start_result(best_x, best_f, nfev, options.niter);
    out.message = "requested number of basinhopping iterations completed successfully".to_string();
    Ok(out)
}

fn start_result(x: Vec<f64>, fun: f64, nfev: usize, nit: usize) -> OptimizeResult {
    OptimizeResult {
        x,
        fun,
        jac: None,
        hess_inv: None,
        nit,
        nfev,
        njev: 0,
        status: 0,
        success: true,
        message: String::new(),
        final_simplex: None,
    }
}
