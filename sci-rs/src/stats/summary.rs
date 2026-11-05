//! More summaries of `scipy.stats`: `binned_statistic_dd` / `binned_statistic_2d`, `ecdf`, `quantile` (with its Hyndman-Fan and
//! Harrell-Davis methods), `mvsdist` and `bayes_mvs`.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use super::describe::{mean, median, var};
use super::dist::{Frozen, InvGamma, Norm, StudentT};
use super::dist2::GenGamma;
use super::transforms::BinStat;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The result of [`binned_statistic_dd`].
#[derive(Clone, Debug, PartialEq)]
pub struct BinnedDd {
    /// The statistic per cell, C-ordered.
    pub statistic: Vec<f64>,
    /// The number of bins in each dimension.
    pub shape: Vec<usize>,
    /// The bin edges of each dimension.
    pub bin_edges: Vec<Vec<f64>>,
    /// For each sample, its bin number in the array of `(bins + 2)` cells per dimension (the outer cells hold outliers), 1-based
    /// inside, raveled in C order.
    pub binnumber: Vec<usize>,
}

fn round_to(x: f64, decimals: i32) -> f64 {
    let f = 10.0_f64.powi(decimals);
    (x * f).round_ties_even() / f
}

/// `scipy.stats.binned_statistic_dd(sample, values, statistic, bins)` with an equal-width number of `bins` per dimension over the
/// range of the data; `sample[i]` is the coordinate list of dimension `i`.
///
/// # Errors
/// `ValueError` for mismatched lengths, no data or a zero number of bins.
pub fn binned_statistic_dd(
    sample: &[Vec<f64>],
    values: &[f64],
    statistic: BinStat,
    bins: &[usize],
) -> Result<BinnedDd> {
    let dims = sample.len();
    if dims == 0 || bins.len() != dims || bins.contains(&0) {
        return Err(value_error(
            "one positive number of bins per dimension is required",
        ));
    }
    let n = values.len();
    if n == 0 || sample.iter().any(|s| s.len() != n) {
        return Err(value_error(
            "the sample and the values must match and be non-empty",
        ));
    }
    let mut edges: Vec<Vec<f64>> = Vec::with_capacity(dims);
    for (s, &nb) in sample.iter().zip(bins) {
        let (mut lo, mut hi) = s
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
                (l.min(v), h.max(v))
            });
        if lo == hi {
            lo -= 0.5;
            hi += 0.5;
        }
        edges.push(
            (0..=nb)
                .map(|k| {
                    if k == nb {
                        hi
                    } else {
                        lo + (hi - lo) * k as f64 / nb as f64
                    }
                })
                .collect(),
        );
    }
    let nbin: Vec<usize> = bins.iter().map(|b| b + 2).collect();
    let mut binnumber = Vec::with_capacity(n);
    let mut cell = Vec::with_capacity(n);
    for i in 0..n {
        let (mut flat, mut inner) = (0usize, 0usize);
        let mut inside = true;
        for d in 0..dims {
            let e = &edges[d];
            let mut k = e.partition_point(|&v| v <= sample[d][i]);
            // the right-most edge belongs to the last bin, compared after rounding like SciPy
            let dmin = e
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(f64::INFINITY, f64::min);
            let decimal = (-dmin.log10()) as i32 + 6;
            if round_to(sample[d][i], decimal) == round_to(e[e.len() - 1], decimal) {
                k = k.saturating_sub(1);
            }
            flat = flat * nbin[d] + k;
            if k == 0 || k > bins[d] {
                inside = false;
            } else {
                inner = inner * bins[d] + (k - 1);
            }
        }
        binnumber.push(flat);
        cell.push(inside.then_some(inner));
    }
    let total: usize = bins.iter().product();
    let mut groups: Vec<Vec<f64>> = vec![Vec::new(); total];
    for (c, v) in cell.iter().zip(values) {
        if let Some(c) = c {
            groups[*c].push(*v);
        }
    }
    let statistic_values = groups
        .iter()
        .map(|g| {
            if g.is_empty() {
                return if matches!(statistic, BinStat::Count | BinStat::Sum) {
                    0.0
                } else {
                    f64::NAN
                };
            }
            match statistic {
                BinStat::Mean => mean(g),
                BinStat::Sum => g.iter().sum(),
                BinStat::Count => g.len() as f64,
                BinStat::Median => median(g),
                BinStat::Std => var(g, 0).sqrt(),
                BinStat::Min => g.iter().copied().fold(f64::INFINITY, f64::min),
                BinStat::Max => g.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            }
        })
        .collect();
    Ok(BinnedDd {
        statistic: statistic_values,
        shape: bins.to_vec(),
        bin_edges: edges,
        binnumber,
    })
}

/// `scipy.stats.binned_statistic_2d(x, y, values, statistic, bins)`.
///
/// # Errors
/// As [`binned_statistic_dd`].
pub fn binned_statistic_2d(
    x: &[f64],
    y: &[f64],
    values: &[f64],
    statistic: BinStat,
    bins: (usize, usize),
) -> Result<BinnedDd> {
    binned_statistic_dd(
        &[x.to_vec(), y.to_vec()],
        values,
        statistic,
        &[bins.0, bins.1],
    )
}

/// The result of [`ecdf`].
#[derive(Clone, Debug, PartialEq)]
pub struct Ecdf {
    /// The distinct sorted values.
    pub quantiles: Vec<f64>,
    /// The empirical distribution function at the quantiles.
    pub cdf: Vec<f64>,
    /// The empirical survival function at the quantiles.
    pub sf: Vec<f64>,
}

impl Ecdf {
    /// The distribution function at `x`.
    #[must_use]
    pub fn cdf_at(&self, x: f64) -> f64 {
        let k = self.quantiles.partition_point(|&q| q <= x);
        if k == 0 { 0.0 } else { self.cdf[k - 1] }
    }

    /// The survival function at `x`.
    #[must_use]
    pub fn sf_at(&self, x: f64) -> f64 {
        let k = self.quantiles.partition_point(|&q| q <= x);
        if k == 0 { 1.0 } else { self.sf[k - 1] }
    }
}

/// `scipy.stats.ecdf(sample)` for an uncensored sample.
///
/// # Errors
/// `ValueError` for an empty or non-finite sample.
pub fn ecdf(sample: &[f64]) -> Result<Ecdf> {
    if sample.is_empty() || sample.iter().any(|v| v.is_nan()) {
        return Err(value_error("`sample` must be non-empty and free of NaN"));
    }
    let mut s = sample.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len() as f64;
    let (mut quantiles, mut cdf) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < s.len() {
        let mut j = i;
        while j < s.len() && s[j] == s[i] {
            j += 1;
        }
        quantiles.push(s[i]);
        cdf.push(j as f64 / n);
        i = j;
    }
    let sf = cdf.iter().map(|c| 1.0 - c).collect();
    Ok(Ecdf { quantiles, cdf, sf })
}

/// The estimation method of [`quantile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantileMethod {
    /// Hyndman-Fan type 1.
    InvertedCdf,
    /// Type 2.
    AveragedInvertedCdf,
    /// Type 3.
    ClosestObservation,
    /// Type 4.
    InterpolatedInvertedCdf,
    /// Type 5.
    Hazen,
    /// Type 6.
    Weibull,
    /// Type 7 (the default).
    Linear,
    /// Type 8.
    MedianUnbiased,
    /// Type 9.
    NormalUnbiased,
    /// The Harrell-Davis estimator (a weighted mean of all the order statistics).
    HarrellDavis,
}

/// `scipy.stats.quantile(x, p, method)` for a sample without NaN.
///
/// # Errors
/// `ValueError` for an empty sample or a probability outside `[0, 1]`.
pub fn quantile(x: &[f64], p: &[f64], method: QuantileMethod) -> Result<Vec<f64>> {
    if x.is_empty() {
        return Err(value_error("`x` must not be empty"));
    }
    if p.iter().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(value_error("`p` must be in the interval [0, 1]"));
    }
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let nf = n as f64;
    let at = |k: i64| s[(k.clamp(1, n as i64) - 1) as usize]; // 1-based order statistic
    Ok(p.iter()
        .map(|&pr| match method {
            QuantileMethod::InvertedCdf | QuantileMethod::AveragedInvertedCdf => {
                let np = nf * pr;
                let j = np.floor();
                let g = np - j;
                let j = j as i64;
                if g > 0.0 {
                    at(j + 1)
                } else if method == QuantileMethod::InvertedCdf {
                    at(j)
                } else {
                    0.5 * (at(j) + at(j + 1))
                }
            }
            QuantileMethod::ClosestObservation => {
                let h = nf * pr - 0.5;
                let j = h.floor();
                let g = h - j;
                let j = j as i64;
                if g == 0.0 && j % 2 == 0 {
                    at(j)
                } else {
                    at(j + 1)
                }
            }
            QuantileMethod::HarrellDavis if pr == 0.0 => s[0],
            QuantileMethod::HarrellDavis if pr == 1.0 => s[n - 1],
            QuantileMethod::HarrellDavis => {
                let (a, b) = (pr * (nf + 1.0), (1.0 - pr) * (nf + 1.0));
                let mut total = 0.0;
                for i in 1..=n {
                    let w =
                        sp::betainc(a, b, i as f64 / nf) - sp::betainc(a, b, (i - 1) as f64 / nf);
                    total += w * s[i - 1];
                }
                total
            }
            _ => {
                let (alpha, beta) = match method {
                    QuantileMethod::InterpolatedInvertedCdf => (0.0, 1.0),
                    QuantileMethod::Hazen => (0.5, 0.5),
                    QuantileMethod::Weibull => (0.0, 0.0),
                    QuantileMethod::Linear => (1.0, 1.0),
                    QuantileMethod::MedianUnbiased => (1.0 / 3.0, 1.0 / 3.0),
                    _ => (3.0 / 8.0, 3.0 / 8.0),
                };
                let h = (nf * pr + (alpha + pr * (1.0 - alpha - beta))).clamp(1.0, nf);
                let j = h.floor();
                let g = h - j;
                let j = j as i64;
                at(j) + g * (at(j + 1) - at(j))
            }
        })
        .collect())
}

/// `scipy.stats.estimated_cdf(x, y, method=...)` for a sample without NaN: the
/// inverse of [`quantile`] on its invertible domain.
///
/// # Errors
/// `ValueError` for an empty sample or for [`QuantileMethod::HarrellDavis`] (which SciPy
/// does not support here either).
pub fn estimated_cdf(x: &[f64], y: &[f64], method: QuantileMethod) -> Result<Vec<f64>> {
    if x.is_empty() {
        return Err(value_error("`x` must not be empty"));
    }
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let nf = n as f64;
    let discontinuous = match method {
        QuantileMethod::InvertedCdf | QuantileMethod::AveragedInvertedCdf => Some(0.0),
        QuantileMethod::ClosestObservation => Some(0.5),
        _ => None,
    };
    let (a, b) = match method {
        QuantileMethod::InterpolatedInvertedCdf => (0.0, 1.0),
        QuantileMethod::Hazen => (0.5, 0.5),
        QuantileMethod::Weibull => (0.0, 0.0),
        QuantileMethod::Linear => (1.0, 1.0),
        QuantileMethod::MedianUnbiased => (1.0 / 3.0, 1.0 / 3.0),
        QuantileMethod::NormalUnbiased => (0.375, 0.375),
        _ if discontinuous.is_some() => (0.0, 0.0),
        _ => return Err(value_error("unsupported `method` for `estimated_cdf`")),
    };
    Ok(y.iter()
        .map(|&v| {
            if v.is_nan() {
                return f64::NAN;
            }
            if v < s[0] {
                return 0.0;
            }
            if v > s[n - 1] {
                return 1.0;
            }
            let jp1 = s.partition_point(|&e| e <= v);
            let p = if let Some(dp) = discontinuous {
                (jp1 as f64 + dp) / nf
            } else {
                let jp1 = jp1.clamp(1.min(n - 1), n - 1);
                let j = jp1.saturating_sub(1);
                let (xj, xjp1) = (s[j], s[jp1]);
                let delta = if xjp1 > xj && xj.is_finite() {
                    (v - xj) / (xjp1 - xj)
                } else {
                    1.0
                };
                (jp1 as f64 + delta - a) / (nf + 1.0 - a - b)
            };
            p.clamp(0.0, 1.0)
        })
        .collect())
}

/// The frozen distributions of [`mvsdist`].
#[derive(Clone, Copy, Debug)]
pub enum MvsDist {
    /// The Bayesian posterior (normal approximation for more than 1000 observations).
    Large {
        /// The mean's distribution.
        mean: Frozen<Norm>,
        /// The standard deviation's distribution.
        std: Frozen<Norm>,
        /// The variance's distribution.
        var: Frozen<Norm>,
    },
    /// The exact posterior.
    Small {
        /// The mean's distribution.
        mean: Frozen<StudentT>,
        /// The standard deviation's distribution.
        std: Frozen<GenGamma>,
        /// The variance's distribution.
        var: Frozen<InvGamma>,
    },
}

/// `scipy.stats.mvsdist(data)`: the posterior distributions of the mean, variance and standard deviation.
///
/// # Errors
/// `ValueError` for fewer than two observations.
pub fn mvsdist(data: &[f64]) -> Result<MvsDist> {
    let n = data.len();
    if n < 2 {
        return Err(value_error("Need at least 2 data-points."));
    }
    let nf = n as f64;
    let xbar = mean(data);
    let c = var(data, 0);
    if n > 1000 {
        return Ok(MvsDist::Large {
            mean: Frozen::new(Norm, xbar, (c / nf).sqrt()),
            std: Frozen::new(Norm, c.sqrt(), (c / (2.0 * nf)).sqrt()),
            var: Frozen::new(Norm, c, (2.0 / nf).sqrt() * c),
        });
    }
    let nm1 = nf - 1.0;
    let fac = nf * c / 2.0;
    let val = nm1 / 2.0;
    Ok(MvsDist::Small {
        mean: Frozen::new(StudentT { df: nm1 }, xbar, (c / nm1).sqrt()),
        std: Frozen::new(GenGamma { a: val, c: -2.0 }, 0.0, fac.sqrt()),
        var: Frozen::new(InvGamma { a: val }, 0.0, fac),
    })
}

/// One estimate of [`bayes_mvs`]: the posterior mean and the credible interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BayesEstimate {
    /// The posterior mean.
    pub statistic: f64,
    /// The credible interval.
    pub minmax: (f64, f64),
}

/// `scipy.stats.bayes_mvs(data, alpha)`: the posterior mean, variance and standard deviation with `alpha` credible intervals.
///
/// # Errors
/// As [`mvsdist`]; `ValueError` unless `0 < alpha < 1`.
pub fn bayes_mvs(
    data: &[f64],
    alpha: f64,
) -> Result<(BayesEstimate, BayesEstimate, BayesEstimate)> {
    if !(0.0 < alpha && alpha < 1.0) {
        return Err(value_error("0 < alpha < 1 is required, but alpha="));
    }
    let est = |m: f64, iv: (f64, f64)| BayesEstimate {
        statistic: m,
        minmax: iv,
    };
    Ok(match mvsdist(data)? {
        MvsDist::Large { mean, std, var } => (
            est(mean.mean(), mean.interval(alpha)),
            est(var.mean(), var.interval(alpha)),
            est(std.mean(), std.interval(alpha)),
        ),
        MvsDist::Small { mean, std, var } => (
            est(mean.mean(), mean.interval(alpha)),
            est(var.mean(), var.interval(alpha)),
            est(std.mean(), std.interval(alpha)),
        ),
    })
}
