//! `scipy.stats.dunnett`: Dunnett's test of several treatment means against a control.
//!
//! SciPy evaluates the multivariate-t probabilities by randomised quasi-Monte Carlo (accurate to about 1e-5). The
//! correlation matrix of Dunnett's statistics has the one-factor form `rho_ij = l_i l_j`, so the probability is the
//! two-dimensional integral over the chi variable and the common normal factor of a product of one-dimensional
//! normal probabilities, evaluated here by adaptive quadrature to about 1e-10.

use super::tests::Alternative;
use crate::integrate::quad_with;
use crate::optimize::brentq;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

/// What [`dunnett`] returns (`scipy.stats._multicomp.DunnettResult`).
#[derive(Clone, Debug)]
pub struct DunnettResult {
    /// The test statistic of every sample against the control.
    pub statistic: Vec<f64>,
    /// The adjusted p-values.
    pub pvalue: Vec<f64>,
    alternative: Alternative,
    lambdas: Vec<f64>,
    df: f64,
    std: f64,
    mean_samples: Vec<f64>,
    mean_control: f64,
    n_samples: Vec<usize>,
    n_control: usize,
}

/// `P(lo <= T_i <= hi for all i)` for the multivariate t with one-factor correlations `l_i l_j`.
fn mvt_box(lambdas: &[f64], df: f64, lo: f64, hi: f64) -> f64 {
    let sd = lambdas
        .iter()
        .map(|l| (1.0 - l * l).max(0.0).sqrt())
        .collect::<Vec<_>>();
    let inner = |s: f64| -> f64 {
        let f = |z: f64| {
            let mut p = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
            for (l, c) in lambdas.iter().zip(&sd) {
                let up = if hi.is_infinite() {
                    1.0
                } else {
                    sp::ndtr((hi * s - l * z) / c)
                };
                let down = if lo.is_infinite() {
                    0.0
                } else {
                    sp::ndtr((lo * s - l * z) / c)
                };
                p *= up - down;
                if p == 0.0 {
                    return 0.0;
                }
            }
            p
        };
        quad_with(f, -10.0, 10.0, 0.0, 1e-12, 200).value
    };
    if df.is_infinite() {
        return inner(1.0);
    }
    // s = sqrt(V / df) with V ~ chi-square(df)
    let half = df / 2.0;
    let log_norm = (half) * half.ln() + std::f64::consts::LN_2 - sp::gammaln(half);
    let density = |s: f64| (log_norm + (df - 1.0) * s.ln() - half * s * s).exp();
    let s_lo = (2.0 * sp::gammaincinv(half, 1e-15) / df).sqrt();
    let s_hi = (2.0 * sp::gammainccinv(half, 1e-15) / df).sqrt();
    let pts = 8;
    (0..pts)
        .map(|i| {
            let a = s_lo + (s_hi - s_lo) * f64::from(i) / f64::from(pts);
            let b = s_lo + (s_hi - s_lo) * f64::from(i + 1) / f64::from(pts);
            quad_with(|s| density(s) * inner(s), a, b, 0.0, 1e-11, 100).value
        })
        .sum()
}

fn pvalue_dunnett(lambdas: &[f64], df: f64, stat: f64, alternative: Alternative) -> f64 {
    let p = match alternative {
        Alternative::TwoSided => mvt_box(lambdas, df, -stat.abs(), stat.abs()),
        Alternative::Greater => mvt_box(lambdas, df, f64::NEG_INFINITY, stat),
        Alternative::Less => mvt_box(lambdas, df, stat, f64::INFINITY),
    };
    1.0 - p
}

/// `scipy.stats.dunnett(*samples, control=control, alternative=alternative)`.
///
/// # Errors
/// `ValueError` for an empty group, no treatment samples, or a non-positive residual degrees of freedom.
pub fn dunnett(
    samples: &[&[f64]],
    control: &[f64],
    alternative: Alternative,
) -> Result<DunnettResult> {
    if samples.is_empty() || control.is_empty() || samples.iter().any(|s| s.is_empty()) {
        return Err(value_error(
            "Control and samples groups must have at least 1 observation",
        ));
    }
    let n_samples: Vec<usize> = samples.iter().map(|s| s.len()).collect();
    let n_control = control.len();
    let n = n_samples.iter().sum::<usize>() + n_control;
    let df = n as i64 - samples.len() as i64 - 1;
    if df < 1 {
        return Err(value_error(
            "Not enough observations for the residual degrees of freedom.",
        ));
    }
    let df = df as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mean_control = mean(control);
    let mean_samples: Vec<f64> = samples.iter().map(|s| mean(s)).collect();
    let ss = |v: &[f64], m: f64| v.iter().map(|x| (x - m).powi(2)).sum::<f64>();
    let s2 = (ss(control, mean_control)
        + samples
            .iter()
            .zip(&mean_samples)
            .map(|(s, &m)| ss(s, m))
            .sum::<f64>())
        / df;
    let std = s2.sqrt();
    let statistic: Vec<f64> = mean_samples
        .iter()
        .zip(&n_samples)
        .map(|(m, &ni)| {
            (m - mean_control) / (1.0 / ni as f64 + 1.0 / n_control as f64).sqrt() / std
        })
        .collect();
    let lambdas: Vec<f64> = n_samples
        .iter()
        .map(|&ni| 1.0 / (n_control as f64 / ni as f64 + 1.0).sqrt())
        .collect();
    let pvalue = statistic
        .iter()
        .map(|&t| pvalue_dunnett(&lambdas, df, t, alternative))
        .collect();
    Ok(DunnettResult {
        statistic,
        pvalue,
        alternative,
        lambdas,
        df,
        std,
        mean_samples,
        mean_control,
        n_samples,
        n_control,
    })
}

impl DunnettResult {
    /// `confidence_interval(confidence_level)`: the simultaneous interval of every `mean_i - mean_control`.
    ///
    /// SciPy finds the critical value with a noisy Brent minimisation (tolerance 1e-3); here the root is found to
    /// full accuracy.
    ///
    /// # Errors
    /// `ValueError` for a level outside `(0, 1)`.
    pub fn confidence_interval(&self, confidence_level: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        if !(0.0 < confidence_level && confidence_level < 1.0) {
            return Err(value_error("Confidence level must be between 0 and 1."));
        }
        let alpha = 1.0 - confidence_level;
        let g = |t: f64| pvalue_dunnett(&self.lambdas, self.df, t, self.alternative) - alpha;
        let (mut lo, mut hi) = (1e-6, 1.0);
        if self.alternative == Alternative::Less {
            lo = -1.0;
            hi = -1e-6;
        }
        let sign = if self.alternative == Alternative::Less {
            -1.0
        } else {
            1.0
        };
        let mut bound = 1.0;
        while g(sign * bound) > 0.0 && bound < 1e6 {
            bound *= 2.0;
        }
        if self.alternative == Alternative::Less {
            lo = -bound;
        } else {
            hi = bound;
        }
        let crit = brentq(g, lo, hi, 1e-13, 4.0 * f64::EPSILON, 200)?.root;
        let allowances: Vec<f64> = self
            .n_samples
            .iter()
            .map(|&n| {
                (crit * self.std * (1.0 / n as f64 + 1.0 / self.n_control as f64).sqrt()).abs()
            })
            .collect();
        let diff: Vec<f64> = self
            .mean_samples
            .iter()
            .map(|m| m - self.mean_control)
            .collect();
        let mut low: Vec<f64> = diff.iter().zip(&allowances).map(|(d, a)| d - a).collect();
        let mut high: Vec<f64> = diff.iter().zip(&allowances).map(|(d, a)| d + a).collect();
        match self.alternative {
            Alternative::Greater => high = vec![f64::INFINITY; diff.len()],
            Alternative::Less => low = vec![f64::NEG_INFINITY; diff.len()],
            Alternative::TwoSided => {}
        }
        Ok((low, high))
    }
}
