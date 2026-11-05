//! `scipy.stats.goodness_of_fit`: Monte Carlo goodness-of-fit tests of a fitted continuous distribution.
//!
//! A [`GofDist`] describes the family by closures: its fit to a sample, cdf, ppf and sampler. The statistic is
//! computed exactly as SciPy does; the p-value comes from a parametric bootstrap with this crate's random
//! generator, so it agrees with SciPy's up to Monte Carlo error but is not the same number for the same seed.

use num_rs::random::{Generator, PCG64, default_rng};

use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

/// The statistic compared by [`goodness_of_fit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GofStatistic {
    /// Anderson-Darling.
    Ad,
    /// Kolmogorov-Smirnov.
    Ks,
    /// Cramer-von Mises.
    Cvm,
    /// Filliben's correlation (small values are significant).
    Filliben,
}

type FitFn = Box<dyn Fn(&[f64]) -> Vec<f64>>;
type CdfFn = Box<dyn Fn(&[f64], f64) -> f64>;
type RvsFn = Box<dyn Fn(&[f64], usize, &mut Generator<PCG64>) -> Vec<f64>>;

/// A continuous distribution family for [`goodness_of_fit`].
pub struct GofDist {
    /// The estimator of the parameters from a sample.
    pub fit: FitFn,
    /// The distribution function `cdf(params, x)`.
    pub cdf: CdfFn,
    /// The inverse distribution function `ppf(params, q)`.
    pub ppf: CdfFn,
    /// The sampler `rvs(params, n, rng)`.
    pub rvs: RvsFn,
}

impl std::fmt::Debug for GofDist {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GofDist { .. }")
    }
}

impl GofDist {
    /// `scipy.stats.norm`, fitted as SciPy's vectorised fit does: the mean and the standard deviation with `ddof = 1`.
    #[must_use]
    pub fn norm() -> Self {
        Self {
            fit: Box::new(|x| {
                let n = x.len() as f64;
                let m = x.iter().sum::<f64>() / n;
                let s = (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
                vec![m, s]
            }),
            cdf: Box::new(|p, x| sp::ndtr((x - p[0]) / p[1])),
            ppf: Box::new(|p, q| p[0] + p[1] * sp::ndtri(q)),
            rvs: Box::new(|p, n, rng| {
                rng.standard_normal(&[n])
                    .to_vec()
                    .iter()
                    .map(|z| p[0] + p[1] * z)
                    .collect()
            }),
        }
    }

    /// `scipy.stats.expon` with its analytic maximum-likelihood fit (`loc = min`, `scale = mean - min`).
    #[must_use]
    pub fn expon() -> Self {
        Self {
            fit: Box::new(|x| {
                let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
                vec![lo, x.iter().sum::<f64>() / x.len() as f64 - lo]
            }),
            cdf: Box::new(|p, x| {
                if x <= p[0] {
                    0.0
                } else {
                    -(-(x - p[0]) / p[1]).exp_m1()
                }
            }),
            ppf: Box::new(|p, q| p[0] - p[1] * (-q).ln_1p()),
            rvs: Box::new(|p, n, rng| {
                rng.random(&[n])
                    .to_vec()
                    .iter()
                    .map(|u| p[0] - p[1] * (-u).ln_1p())
                    .collect()
            }),
        }
    }
}

/// What [`goodness_of_fit`] returns.
#[derive(Clone, Debug)]
pub struct GofResult {
    /// The parameters fitted to the data.
    pub fit_params: Vec<f64>,
    /// The statistic of the data against the distribution refitted to it.
    pub statistic: f64,
    /// The Monte Carlo p-value.
    pub pvalue: f64,
    /// The statistic of every simulated sample.
    pub null_distribution: Vec<f64>,
}

fn statistic_value(dist: &GofDist, params: &[f64], data: &[f64], which: GofStatistic) -> f64 {
    let mut x = data.to_vec();
    x.sort_by(f64::total_cmp);
    let n = x.len();
    let nf = n as f64;
    match which {
        GofStatistic::Ad => {
            let cdf: Vec<f64> = x.iter().map(|&v| (dist.cdf)(params, v)).collect();
            let s: f64 = (0..n)
                .map(|i| {
                    (2.0 * (i + 1) as f64 - 1.0) / nf * (cdf[i].ln() + (-cdf[n - 1 - i]).ln_1p())
                })
                .sum();
            -nf - s
        }
        GofStatistic::Ks => {
            let cdf: Vec<f64> = x.iter().map(|&v| (dist.cdf)(params, v)).collect();
            let dplus = (0..n)
                .map(|i| (i + 1) as f64 / nf - cdf[i])
                .fold(f64::NEG_INFINITY, f64::max);
            let dminus = (0..n)
                .map(|i| cdf[i] - i as f64 / nf)
                .fold(f64::NEG_INFINITY, f64::max);
            dplus.max(dminus)
        }
        GofStatistic::Cvm => {
            let w: f64 = x
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    ((2.0 * (i + 1) as f64 - 1.0) / (2.0 * nf) - (dist.cdf)(params, v)).powi(2)
                })
                .sum();
            1.0 / (12.0 * nf) + w
        }
        GofStatistic::Filliben => {
            let m: Vec<f64> = (1..=n)
                .map(|k| (dist.ppf)(params, sp::betaincinv(k as f64, nf + 1.0 - k as f64, 0.5)))
                .collect();
            let (mx, mm) = (x.iter().sum::<f64>() / nf, m.iter().sum::<f64>() / nf);
            let num: f64 = x.iter().zip(&m).map(|(a, b)| (a - mx) * (b - mm)).sum();
            let (dx, dm) = (
                x.iter().map(|a| (a - mx).powi(2)).sum::<f64>().sqrt(),
                m.iter().map(|b| (b - mm).powi(2)).sum::<f64>().sqrt(),
            );
            num / (dx * dm)
        }
    }
}

/// `scipy.stats.goodness_of_fit(dist, data, statistic=statistic, n_mc_samples=n_mc_samples)` for a family with no
/// fixed parameters.
///
/// # Errors
/// `ValueError` for fewer than three observations.
pub fn goodness_of_fit(
    dist: &GofDist,
    data: &[f64],
    statistic: GofStatistic,
    n_mc_samples: usize,
    seed: u64,
) -> Result<GofResult> {
    if data.len() < 3 {
        return Err(NumError::new(
            ErrorKind::Value,
            "`data` needs at least three observations",
        ));
    }
    let params = (dist.fit)(data);
    let observed = statistic_value(dist, &(dist.fit)(data), data, statistic);
    let mut rng = default_rng(Some(u128::from(seed)));
    let mut null = Vec::with_capacity(n_mc_samples);
    for _ in 0..n_mc_samples {
        let sample = (dist.rvs)(&params, data.len(), &mut rng);
        let fitted = (dist.fit)(&sample);
        null.push(statistic_value(dist, &fitted, &sample, statistic));
    }
    let gamma = observed.abs() * 1e-14;
    let count = null
        .iter()
        .filter(|&&v| match statistic {
            GofStatistic::Filliben => v <= observed + gamma,
            _ => v >= observed - gamma,
        })
        .count();
    Ok(GofResult {
        fit_params: params,
        statistic: observed,
        pvalue: (count + 1) as f64 / (n_mc_samples + 1) as f64,
        null_distribution: null,
    })
}
