//! Probability plots and the Box-Cox / Yeo-Johnson normality searches of `scipy.stats`: `probplot`, `ppcc_plot`, `ppcc_max`,
//! `boxcox_normplot`, `yeojohnson_normplot`, `boxcox_normmax` and `yeojohnson_normmax` (the data of the plots; nothing is drawn).

#![allow(clippy::cast_precision_loss)]

use super::dist::{Frozen, Norm};
use super::tests::{linregress, pearsonr};
use super::transforms::{boxcox_llf, boxcox_transform, yeojohnson_llf, yeojohnson_transform};
use crate::optimize::{Brack, brent, fminbound};
use crate::{ErrorKind, NumError, Result};

fn sorted_copy(a: &[f64]) -> Vec<f64> {
    let mut v = a.to_vec();
    v.sort_by(f64::total_cmp);
    v
}

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The medians of the uniform order statistics (Filliben's estimate) for a sample of size `n`.
fn uniform_order_statistic_medians(n: usize) -> Vec<f64> {
    let nf = n as f64;
    let mut v = vec![0.0; n];
    v[n - 1] = 0.5_f64.powf(1.0 / nf);
    v[0] = 1.0 - v[n - 1];
    for (i, slot) in v.iter_mut().enumerate().take(n - 1).skip(1) {
        *slot = ((i + 1) as f64 - 0.3175) / (nf + 0.365);
    }
    v
}

/// The result of [`probplot`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProbPlot {
    /// The theoretical quantiles.
    pub osm: Vec<f64>,
    /// The ordered values.
    pub osr: Vec<f64>,
    /// The least-squares line through the points: `(slope, intercept, r)`.
    pub fit: Option<(f64, f64, f64)>,
}

/// `scipy.stats.probplot(x, dist, fit)`: the quantile-quantile data of the sample against a distribution with quantile function
/// `ppf`.
///
/// # Errors
/// `ValueError` for an empty sample (when fitting, for fewer than two points).
pub fn probplot(x: &[f64], ppf: impl Fn(f64) -> f64, fit: bool) -> Result<ProbPlot> {
    if x.is_empty() {
        return Err(value_error("x must not be empty"));
    }
    let osm: Vec<f64> = uniform_order_statistic_medians(x.len())
        .into_iter()
        .map(ppf)
        .collect();
    let osr = sorted_copy(x);
    let fit = if fit {
        let r = linregress(&osm, &osr)?;
        Some((r.slope, r.intercept, r.rvalue))
    } else {
        None
    };
    Ok(ProbPlot { osm, osr, fit })
}

/// The probability plot against the standard normal distribution.
///
/// # Errors
/// As [`probplot`].
pub fn probplot_norm(x: &[f64], fit: bool) -> Result<ProbPlot> {
    let norm = Frozen::new(Norm, 0.0, 1.0);
    probplot(x, |q| norm.ppf(q), fit)
}

/// `scipy.stats.ppcc_plot(x, a, b, dist, N)`: the probability-plot correlation coefficient for shape values on a grid, for a
/// family of quantile functions `ppf(q, shape)`.
///
/// # Errors
/// `ValueError` unless `b > a`.
pub fn ppcc_plot(
    x: &[f64],
    a: f64,
    b: f64,
    ppf: impl Fn(f64, f64) -> f64,
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if b <= a {
        return Err(value_error("`b` has to be larger than `a`."));
    }
    let svals: Vec<f64> = (0..n)
        .map(|k| {
            if n == 1 {
                a
            } else {
                a + (b - a) * k as f64 / (n - 1) as f64
            }
        })
        .collect();
    let mut ppcc = Vec::with_capacity(n);
    for &s in &svals {
        let plot = probplot(x, |q| ppf(q, s), true)?;
        ppcc.push(plot.fit.map_or(f64::NAN, |f| f.2));
    }
    Ok((svals, ppcc))
}

/// `scipy.stats.ppcc_max(x, brack, dist)`: the shape that maximises the probability-plot correlation coefficient.
///
/// # Errors
/// As [`brent`] and [`pearsonr`].
pub fn ppcc_max(x: &[f64], brack: (f64, f64), ppf: impl Fn(f64, f64) -> f64) -> Result<f64> {
    let osm = uniform_order_statistic_medians(x.len());
    let osr = sorted_copy(x);
    let r = brent(
        |shape| {
            let xv: Vec<f64> = osm.iter().map(|&q| ppf(q, shape)).collect();
            pearsonr(&xv, &osr).map_or(f64::NAN, |t| 1.0 - t.statistic)
        },
        Brack::Pair(brack.0, brack.1),
        1.48e-8,
        500,
    )?;
    Ok(r.x)
}

fn normplot(
    x: &[f64],
    la: f64,
    lb: f64,
    n: usize,
    transform: impl Fn(&[f64], f64) -> Result<Vec<f64>>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if lb <= la {
        return Err(value_error("`lb` has to be larger than `la`."));
    }
    let lmbdas: Vec<f64> = (0..n)
        .map(|k| {
            if n == 1 {
                la
            } else {
                la + (lb - la) * k as f64 / (n - 1) as f64
            }
        })
        .collect();
    let mut ppcc = Vec::with_capacity(n);
    for &l in &lmbdas {
        let z = transform(x, l)?;
        ppcc.push(probplot_norm(&z, true)?.fit.map_or(f64::NAN, |f| f.2));
    }
    Ok((lmbdas, ppcc))
}

/// `scipy.stats.boxcox_normplot(x, la, lb, N)`: the normal probability-plot correlation of the Box-Cox transform for `lmbda` on a
/// grid.
///
/// # Errors
/// `ValueError` unless `lb > la` and `x` is positive.
pub fn boxcox_normplot(x: &[f64], la: f64, lb: f64, n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    normplot(x, la, lb, n, boxcox_transform)
}

/// `scipy.stats.yeojohnson_normplot(x, la, lb, N)`.
///
/// # Errors
/// `ValueError` unless `lb > la`.
pub fn yeojohnson_normplot(x: &[f64], la: f64, lb: f64, n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    normplot(x, la, lb, n, |d, l| Ok(yeojohnson_transform(d, l)))
}

/// How `boxcox_normmax` picks `lmbda`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormMaxMethod {
    /// Maximise the correlation of the normal probability plot (the default).
    Pearsonr,
    /// Maximise the log-likelihood.
    Mle,
}

/// `scipy.stats.boxcox_normmax(x, brack, method)` (the overflow guard `ymax` is not applied).
///
/// # Errors
/// `ValueError` unless `x` is positive and finite.
pub fn boxcox_normmax(x: &[f64], brack: (f64, f64), method: NormMaxMethod) -> Result<f64> {
    if !x.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(value_error(
            "The `x` argument of `boxcox_normmax` must contain only positive, finite, real numbers.",
        ));
    }
    let b = Brack::Pair(brack.0, brack.1);
    let r = match method {
        NormMaxMethod::Mle => brent(
            |l| boxcox_llf(l, x).map_or(f64::NAN, |v| -v),
            b,
            1.48e-8,
            500,
        )?,
        NormMaxMethod::Pearsonr => {
            let norm = Frozen::new(Norm, 0.0, 1.0);
            let xv: Vec<f64> = uniform_order_statistic_medians(x.len())
                .into_iter()
                .map(|q| norm.ppf(q))
                .collect();
            brent(
                |l| {
                    boxcox_transform(x, l)
                        .and_then(|y| pearsonr(&xv, &sorted_copy(&y)))
                        .map_or(f64::NAN, |t| 1.0 - t.statistic)
                },
                b,
                1.48e-8,
                500,
            )?
        }
    };
    Ok(r.x)
}

/// `scipy.stats.yeojohnson_normmax(x)`: the `lmbda` that maximises the Yeo-Johnson log-likelihood, searched between bounds that
/// keep the transform finite.
///
/// # Errors
/// `ValueError` for non-finite data.
pub fn yeojohnson_normmax(x: &[f64]) -> Result<f64> {
    if !x.iter().all(|v| v.is_finite()) {
        return Err(value_error("Yeo-Johnson input must be finite."));
    }
    if x.iter().all(|v| *v == 0.0) {
        return Ok(1.0);
    }
    let max_abs = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let log1p_max_x = (20.0 * max_abs).ln_1p();
    let log_eps = f64::EPSILON.ln();
    let log_tiny = (f64::MIN_POSITIVE.ln() - log_eps) / 2.0;
    let log_max = (f64::MAX.ln() + log_eps) / 2.0;
    let (mut lb, mut ub) = (log_tiny / log1p_max_x, log_max / log1p_max_x);
    if x.iter().all(|v| *v < 0.0) {
        (lb, ub) = (2.0 - ub, 2.0 - lb);
    } else if x.iter().any(|v| *v < 0.0) {
        (lb, ub) = ((2.0 - ub).max(lb), (2.0 - lb).min(ub));
    }
    let neg = |l: f64| {
        let v = yeojohnson_llf(l, x);
        if v.is_infinite() { f64::INFINITY } else { -v }
    };
    Ok(fminbound(neg, lb, ub, 1.48e-8, 500)?.x)
}
