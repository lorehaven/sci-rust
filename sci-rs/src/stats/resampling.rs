//! Resampling tests of `scipy.stats`: `permutation_test` (independent samples), `monte_carlo_test`, `bootstrap`, `bws_test`, and
//! their method descriptions (`PermutationMethod`, `MonteCarloMethod`, `BootstrapMethod`). Random numbers come from a NumPy-compatible
//! [`Generator`] in the order SciPy draws them, so a seed gives SciPy's resamples.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use num_rs::random::{BitGenerator, Generator};

use super::describe::{RankMethod, rankdata};
use super::summary::{QuantileMethod, quantile};
use super::tests::Alternative;
use crate::special::{ndtr, ndtri};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A statistic of several samples.
pub type Statistic<'a> = &'a dyn Fn(&[&[f64]]) -> f64;

/// `scipy.stats.PermutationMethod`: how a resampling test computes its p-value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermutationMethod {
    /// The number of random permutations (the test is exact when this reaches the number of distinct ones).
    pub n_resamples: usize,
}

impl Default for PermutationMethod {
    fn default() -> Self {
        Self { n_resamples: 9999 }
    }
}

/// `scipy.stats.MonteCarloMethod`: the number of Monte Carlo samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonteCarloMethod {
    /// The number of simulated data sets.
    pub n_resamples: usize,
}

impl Default for MonteCarloMethod {
    fn default() -> Self {
        Self { n_resamples: 9999 }
    }
}

/// The kind of confidence interval of [`bootstrap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BootstrapKind {
    /// Bias-corrected and accelerated (the default).
    #[default]
    Bca,
    /// Percentile.
    Percentile,
    /// Basic (reverse percentile).
    Basic,
}

/// `scipy.stats.BootstrapMethod`: how a test or interval uses the bootstrap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootstrapMethod {
    /// The number of resamples.
    pub n_resamples: usize,
    /// The kind of interval.
    pub method: BootstrapKind,
}

impl Default for BootstrapMethod {
    fn default() -> Self {
        Self {
            n_resamples: 9999,
            method: BootstrapKind::Bca,
        }
    }
}

/// The result of [`permutation_test`], [`monte_carlo_test`] and [`bws_test`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResamplingTest {
    /// The statistic of the observed data.
    pub statistic: f64,
    /// The p-value.
    pub pvalue: f64,
    /// The statistic under the null hypothesis.
    pub null_distribution: Vec<f64>,
}

fn p_value(
    null: &[f64],
    observed: f64,
    n: usize,
    adjustment: usize,
    alternative: Alternative,
) -> f64 {
    let gamma = (observed * f64::EPSILON * 100.0).abs();
    let adj = adjustment as f64;
    let denom = n as f64 + adj;
    let less = (null.iter().filter(|&&v| v <= observed + gamma).count() as f64 + adj) / denom;
    let greater = (null.iter().filter(|&&v| v >= observed - gamma).count() as f64 + adj) / denom;
    let p = match alternative {
        Alternative::Less => less,
        Alternative::Greater => greater,
        Alternative::TwoSided => less.min(greater) * 2.0,
    };
    if observed.is_nan() {
        f64::NAN
    } else {
        p.clamp(0.0, 1.0)
    }
}

fn comb(n: u128, k: u128) -> u128 {
    let k = k.min(n - k);
    (1..=k).fold(1u128, |acc, i| acc.saturating_mul(n - k + i) / i)
}

/// All ways to split `0..n` into groups of the given sizes, in SciPy's order, each as a permutation of the indices.
fn all_partitions(
    sizes: &[usize],
    rest: &[usize],
    prefix: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    let Some((&first, tail)) = sizes.split_first() else {
        out.push(prefix.clone());
        return;
    };
    let mut choice = Vec::new();
    combinations(rest, first, 0, &mut choice, &mut |c| {
        let remaining: Vec<usize> = rest.iter().copied().filter(|v| !c.contains(v)).collect();
        let len = prefix.len();
        prefix.extend(c);
        all_partitions(tail, &remaining, prefix, out);
        prefix.truncate(len);
    });
}

fn combinations(
    items: &[usize],
    k: usize,
    start: usize,
    current: &mut Vec<usize>,
    f: &mut dyn FnMut(&[usize]),
) {
    if current.len() == k {
        f(current);
        return;
    }
    for i in start..items.len() {
        current.push(items[i]);
        combinations(items, k, i + 1, current, f);
        current.pop();
    }
}

/// `scipy.stats.permutation_test(data, statistic, permutation_type='independent', n_resamples, alternative, rng)`.
///
/// # Errors
/// `ValueError` for fewer than two samples, a sample with fewer than two observations, or `n_resamples == 0`.
pub fn permutation_test<B: BitGenerator>(
    data: &[&[f64]],
    statistic: Statistic<'_>,
    n_resamples: usize,
    alternative: Alternative,
    rng: &mut Generator<B>,
) -> Result<ResamplingTest> {
    if data.len() < 2 {
        return Err(value_error(
            "`data` must be a tuple containing at least two samples",
        ));
    }
    if data.iter().any(|s| s.len() <= 1) {
        return Err(value_error(
            "each sample in `data` must contain two or more observations along `axis`.",
        ));
    }
    if n_resamples == 0 {
        return Err(value_error("`n_resamples` must be a positive integer."));
    }
    let observed = statistic(data);
    let sizes: Vec<usize> = data.iter().map(|s| s.len()).collect();
    let total: usize = sizes.iter().sum();
    let pooled: Vec<f64> = data.iter().flat_map(|s| s.iter().copied()).collect();
    let mut cum = vec![0usize];
    for s in &sizes {
        cum.push(cum.last().copied().unwrap_or(0) + s);
    }
    let n_max = (0..sizes.len()).fold(1u128, |acc, k| {
        acc.saturating_mul(comb(cum[k + 1] as u128, cum[k] as u128))
    });
    let evaluate = |perm: &[usize]| -> f64 {
        let arranged: Vec<f64> = perm.iter().map(|&i| pooled[i]).collect();
        let parts: Vec<&[f64]> = (0..sizes.len())
            .map(|k| &arranged[cum[k]..cum[k + 1]])
            .collect();
        statistic(&parts)
    };
    let (null, n_used, exact) = if (n_resamples as u128) >= n_max {
        let mut perms = Vec::new();
        let all: Vec<usize> = (0..total).collect();
        all_partitions(&sizes, &all, &mut Vec::new(), &mut perms);
        let null: Vec<f64> = perms.iter().map(|p| evaluate(p)).collect();
        let n = null.len();
        (null, n, true)
    } else {
        let null: Vec<f64> = (0..n_resamples)
            .map(|_| {
                let perm: Vec<usize> = rng
                    .permutation(total)
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                evaluate(&perm)
            })
            .collect();
        (null, n_resamples, false)
    };
    let pvalue = p_value(&null, observed, n_used, usize::from(!exact), alternative);
    Ok(ResamplingTest {
        statistic: observed,
        pvalue,
        null_distribution: null,
    })
}

/// A source of simulated samples: called with `(rows, cols)`, it returns `rows * cols` values in row-major order.
pub type Rvs<'a> = &'a mut dyn FnMut(usize, usize) -> Vec<f64>;

/// `scipy.stats.monte_carlo_test(data, rvs, statistic, n_resamples, alternative)`.
///
/// # Errors
/// `ValueError` if `rvs` and `data` differ in length, or `n_resamples == 0`.
pub fn monte_carlo_test(
    data: &[&[f64]],
    rvs: &mut [Rvs<'_>],
    statistic: Statistic<'_>,
    n_resamples: usize,
    alternative: Alternative,
) -> Result<ResamplingTest> {
    if rvs.len() != data.len() {
        return Err(value_error(
            "If `rvs` is a sequence, `len(rvs)` must equal `len(data)`.",
        ));
    }
    if n_resamples == 0 {
        return Err(value_error("`n_resamples` must be a positive integer."));
    }
    let observed = statistic(data);
    let draws: Vec<Vec<f64>> = data
        .iter()
        .zip(rvs.iter_mut())
        .map(|(s, f)| f(n_resamples, s.len()))
        .collect();
    let mut null = Vec::with_capacity(n_resamples);
    for r in 0..n_resamples {
        let parts: Vec<&[f64]> = data
            .iter()
            .zip(&draws)
            .map(|(s, d)| &d[r * s.len()..(r + 1) * s.len()])
            .collect();
        null.push(statistic(&parts));
    }
    let pvalue = p_value(&null, observed, n_resamples, 1, alternative);
    Ok(ResamplingTest {
        statistic: observed,
        pvalue,
        null_distribution: null,
    })
}

/// The result of [`bootstrap`].
#[derive(Clone, Debug, PartialEq)]
pub struct BootstrapResult {
    /// The lower end of the confidence interval.
    pub low: f64,
    /// The upper end of the confidence interval.
    pub high: f64,
    /// The bootstrap distribution of the statistic.
    pub bootstrap_distribution: Vec<f64>,
    /// Its standard deviation (`ddof = 1`).
    pub standard_error: f64,
}

fn percentile_of_score(a: &[f64], score: f64) -> f64 {
    let lt = a.iter().filter(|&&v| v < score).count();
    let le = a.iter().filter(|&&v| v <= score).count();
    (lt + le) as f64 / (2 * a.len()) as f64
}

/// `scipy.stats.bootstrap(data, statistic, n_resamples, paired, confidence_level, alternative, method, rng)`.
///
/// # Errors
/// `ValueError` for no samples, a sample with fewer than two observations, unequal lengths when `paired`, a confidence level
/// outside `(0, 1)` or `n_resamples == 0`.
pub fn bootstrap<B: BitGenerator>(
    data: &[&[f64]],
    statistic: Statistic<'_>,
    method: BootstrapMethod,
    paired: bool,
    confidence_level: f64,
    alternative: Alternative,
    rng: &mut Generator<B>,
) -> Result<BootstrapResult> {
    if data.is_empty() {
        return Err(value_error("`data` must contain at least one sample."));
    }
    if data.iter().any(|s| s.len() <= 1) {
        return Err(value_error(
            "each sample in `data` must contain two or more observations along `axis`.",
        ));
    }
    if paired && data.iter().any(|s| s.len() != data[0].len()) {
        return Err(value_error(
            "When `paired is True`, all samples must have the same length along `axis`",
        ));
    }
    if method.n_resamples == 0 {
        return Err(value_error(
            "Either `bootstrap_result.bootstrap_distribution.size` or `n_resamples` must be positive.",
        ));
    }
    let nr = method.n_resamples;
    let draw = |rng: &mut Generator<B>, n: usize| -> Result<Vec<usize>> {
        let n_i = i128::try_from(n).unwrap_or(i128::MAX);
        Ok(rng
            .integers::<i64>(0, n_i, &[nr, n], false)?
            .to_vec()
            .into_iter()
            .map(|v| v as usize)
            .collect())
    };
    let mut dist = Vec::with_capacity(nr);
    if paired {
        let n = data[0].len();
        let idx = draw(rng, n)?;
        for r in 0..nr {
            let rows: Vec<Vec<f64>> = data
                .iter()
                .map(|s| idx[r * n..(r + 1) * n].iter().map(|&i| s[i]).collect())
                .collect();
            let parts: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            dist.push(statistic(&parts));
        }
    } else {
        let idxs: Vec<Vec<usize>> = data
            .iter()
            .map(|s| draw(rng, s.len()))
            .collect::<Result<_>>()?;
        for r in 0..nr {
            let rows: Vec<Vec<f64>> = data
                .iter()
                .zip(&idxs)
                .map(|(s, idx)| {
                    let n = s.len();
                    idx[r * n..(r + 1) * n].iter().map(|&i| s[i]).collect()
                })
                .collect();
            let parts: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            dist.push(statistic(&parts));
        }
    }
    let alpha = if alternative == Alternative::TwoSided {
        (1.0 - confidence_level) / 2.0
    } else {
        1.0 - confidence_level
    };
    let (a1, a2) = if method.method == BootstrapKind::Bca {
        bca_interval(data, statistic, paired, alpha, &dist)
    } else {
        (alpha, 1.0 - alpha)
    };
    let q = quantile(&dist, &[a1, a2], QuantileMethod::Linear)?;
    let (mut lo, mut hi) = (q[0], q[1]);
    if method.method == BootstrapKind::Basic {
        let theta = statistic(data);
        (lo, hi) = (2.0 * theta - hi, 2.0 * theta - lo);
    }
    match alternative {
        Alternative::Less => lo = f64::NEG_INFINITY,
        Alternative::Greater => hi = f64::INFINITY,
        Alternative::TwoSided => {}
    }
    let n = dist.len() as f64;
    let mean = dist.iter().sum::<f64>() / n;
    let se = (dist.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    Ok(BootstrapResult {
        low: lo,
        high: hi,
        bootstrap_distribution: dist,
        standard_error: se,
    })
}

fn bca_interval(
    data: &[&[f64]],
    statistic: Statistic<'_>,
    paired: bool,
    alpha: f64,
    theta_b: &[f64],
) -> (f64, f64) {
    let theta_hat = statistic(data);
    let z0 = ndtri(percentile_of_score(theta_b, theta_hat));
    // jackknife: leave one observation out of each sample in turn (all samples together when paired)
    let mut nums = 0.0;
    let mut dens = 0.0;
    let groups: Vec<Vec<usize>> = if paired {
        vec![vec![0]]
    } else {
        (0..data.len()).map(|j| vec![j]).collect()
    };
    for g in &groups {
        let n = data[g[0]].len();
        let stats: Vec<f64> = (0..n)
            .map(|i| {
                let rows: Vec<Vec<f64>> = data
                    .iter()
                    .enumerate()
                    .map(|(j, s)| {
                        if paired || g[0] == j {
                            s.iter()
                                .enumerate()
                                .filter(|&(k, _)| k != i)
                                .map(|(_, &v)| v)
                                .collect()
                        } else {
                            s.to_vec()
                        }
                    })
                    .collect();
                let parts: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
                statistic(&parts)
            })
            .collect();
        let nf = n as f64;
        let mean = stats.iter().sum::<f64>() / nf;
        let u: Vec<f64> = stats.iter().map(|t| (nf - 1.0) * (mean - t)).collect();
        nums += u.iter().map(|v| v.powi(3)).sum::<f64>() / nf.powi(3);
        dens += u.iter().map(|v| v.powi(2)).sum::<f64>() / nf.powi(2);
    }
    let a_hat = nums / 6.0 / dens.powf(1.5);
    let z_alpha = ndtri(alpha);
    let num1 = z0 + z_alpha;
    let num2 = z0 - z_alpha;
    (
        ndtr(z0 + num1 / (1.0 - a_hat * num1)),
        ndtr(z0 + num2 / (1.0 - a_hat * num2)),
    )
}

/// `scipy.stats.bws_test(x, y, alternative, method)`: the Baumgartner-Weiss-Schindler two-sample test, by permutation.
///
/// # Errors
/// `ValueError` for a sample with fewer than two observations.
pub fn bws_test<B: BitGenerator>(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: PermutationMethod,
    rng: &mut Generator<B>,
) -> Result<ResamplingTest> {
    if x.len() < 2 || y.len() < 2 {
        return Err(value_error(
            "`x` and `y` must contain at least two observations each.",
        ));
    }
    let pooled: Vec<f64> = x.iter().chain(y).copied().collect();
    let ranks = rankdata(&pooled, RankMethod::Average);
    let (rx, ry) = ranks.split_at(x.len());
    let two_sided = alternative == Alternative::TwoSided;
    let stat = move |parts: &[&[f64]]| -> f64 {
        let (mut a, mut b) = (parts[0].to_vec(), parts[1].to_vec());
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        let (n, m) = (a.len() as f64, b.len() as f64);
        let side = |v: &[f64], own: f64, other: f64| -> f64 {
            let mut s = 0.0;
            for (k, &r) in v.iter().enumerate() {
                let i = (k + 1) as f64;
                let num = r - (m + n) / own * i;
                let num = if two_sided {
                    num * num
                } else {
                    num * num.abs()
                };
                let den = i / (own + 1.0) * (1.0 - i / (own + 1.0)) * other * (m + n) / own;
                s += num / den;
            }
            s / own
        };
        let bx = side(&a, n, m);
        let by = side(&b, m, n);
        if two_sided {
            (bx + by) / 2.0
        } else {
            (bx - by) / 2.0
        }
    };
    let alt = if alternative == Alternative::Less {
        Alternative::Less
    } else {
        Alternative::Greater
    };
    permutation_test(&[rx, ry], &stat, method.n_resamples, alt, rng)
}

/// The result of [`power`].
#[derive(Clone, Debug, PartialEq)]
pub struct PowerResult {
    /// The fraction of simulated p-values below the significance level.
    pub power: f64,
    /// The simulated p-values.
    pub pvalues: Vec<f64>,
}

/// `scipy.stats.power(test, rvs, n_observations, significance=, n_resamples=)`: the power of `test` (a function from samples to a
/// p-value) estimated by simulation. `rvs[i](rows, cols)` draws the `i`-th sample (`rows * cols` values, row by row); one sample
/// of `n_observations[i]` values is drawn per resample, all resamples of one sample at once.
///
/// # Errors
/// `ValueError` if `rvs` and `n_observations` differ in length, `significance` is outside `[0, 1]` or `n_resamples == 0`.
pub fn power(
    test: &dyn Fn(&[&[f64]]) -> f64,
    rvs: &mut [Rvs<'_>],
    n_observations: &[usize],
    significance: f64,
    n_resamples: usize,
) -> Result<PowerResult> {
    if rvs.len() != n_observations.len() {
        return Err(value_error(
            "If `rvs` is a sequence, `len(rvs)` must equal `len(n_observations)`.",
        ));
    }
    if !(0.0..=1.0).contains(&significance) {
        return Err(value_error(
            "All elements of `significance` must be between 0. and 1.",
        ));
    }
    if n_resamples == 0 {
        return Err(value_error("`n_resamples` must be a positive integer."));
    }
    let draws: Vec<Vec<f64>> = rvs
        .iter_mut()
        .zip(n_observations)
        .map(|(f, &n)| f(n_resamples, n))
        .collect();
    let mut pvalues = Vec::with_capacity(n_resamples);
    for r in 0..n_resamples {
        let parts: Vec<&[f64]> = draws
            .iter()
            .zip(n_observations)
            .map(|(d, &n)| &d[r * n..(r + 1) * n])
            .collect();
        pvalues.push(test(&parts));
    }
    let power = pvalues.iter().filter(|&&p| p < significance).count() as f64 / n_resamples as f64;
    Ok(PowerResult { power, pvalues })
}
