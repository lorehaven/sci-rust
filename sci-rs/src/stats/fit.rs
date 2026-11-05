//! `scipy.stats.fit`: maximum-likelihood fitting of a distribution to data within bounds on its parameters.

use crate::optimize::{Bounds, DeOptions, NelderMeadOptions, differential_evolution, nelder_mead};
use crate::{ErrorKind, NumError, Result};

/// What [`fit`] returns (`scipy.stats.FitResult`).
#[derive(Clone, Debug, PartialEq)]
pub struct FitResult {
    /// The fitted parameters, in the order of `bounds`.
    pub params: Vec<f64>,
    /// The negative log-likelihood of the data at `params`.
    pub nllf: f64,
    /// Whether the optimiser converged.
    pub success: bool,
    /// Describes the status.
    pub message: String,
}

/// `scipy.stats.fit(dist, data, bounds)` with `method='mle'`.
///
/// `logpdf(params, x)` is the log of the density of the distribution with the parameters `params` (its shapes,
/// then location and scale, in the order of `bounds`); a data point outside the support makes the likelihood
/// zero, as in SciPy. The objective is minimised by differential evolution, which is then polished by
/// Nelder-Mead with tight tolerances inside the bounds, so the result is the maximum-likelihood estimate to
/// about 1e-9; SciPy's default optimiser is an unseeded differential evolution polished by L-BFGS-B, which
/// agrees to its own tolerance.
///
/// # Errors
/// `ValueError` for empty `data` or `bounds`, or a bound with `lb >= ub`.
pub fn fit(
    logpdf: impl Fn(&[f64], f64) -> f64,
    data: &[f64],
    bounds: &[(f64, f64)],
    seed: u64,
) -> Result<FitResult> {
    if data.is_empty() || bounds.is_empty() {
        return Err(NumError::new(
            ErrorKind::Value,
            "`data` and `bounds` must not be empty",
        ));
    }
    let nllf = |p: &[f64]| -> f64 {
        let mut total = 0.0;
        for &x in data {
            let l = logpdf(p, x);
            if l.is_nan() || l == f64::NEG_INFINITY {
                return f64::INFINITY;
            }
            total -= l;
        }
        total
    };
    let b = Bounds {
        lb: bounds.iter().map(|p| p.0).collect(),
        ub: bounds.iter().map(|p| p.1).collect(),
    };
    let de = differential_evolution(
        nllf,
        &b,
        &DeOptions {
            seed,
            ..DeOptions::default()
        },
    )?;
    let polished = nelder_mead(
        nllf,
        &de.x,
        &NelderMeadOptions {
            xatol: 1e-11,
            fatol: 1e-13,
            maxiter: Some(20_000),
            maxfev: Some(40_000),
            bounds: Some(b),
            ..NelderMeadOptions::default()
        },
    )?;
    let (params, value) = if polished.fun <= de.fun {
        (polished.x, polished.fun)
    } else {
        (de.x, de.fun)
    };
    Ok(FitResult {
        params,
        nllf: value,
        success: de.success || polished.success,
        message: polished.message,
    })
}
