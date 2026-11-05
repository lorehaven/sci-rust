//! Power transformations (`boxcox`, `yeojohnson`), outlier clipping (`sigmaclip`), `zmap`, binned frequencies (`cumfreq`,
//! `relfreq`) and `binned_statistic`.

use super::describe::{mean, median, var};
use crate::optimize::{Brack, brent};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.stats.boxcox(x, lmbda)` for a given `lmbda`.
///
/// # Errors
/// `ValueError` unless every value is positive.
pub fn boxcox_transform(x: &[f64], lmbda: f64) -> Result<Vec<f64>> {
    if x.iter().any(|v| *v <= 0.0) {
        return Err(value_error("Data must be positive."));
    }
    Ok(x.iter()
        .map(|v| {
            if lmbda == 0.0 {
                v.ln()
            } else {
                (lmbda * v.ln()).exp_m1() / lmbda
            }
        })
        .collect())
}

/// `scipy.stats.boxcox_llf(lmb, data)`: the log-likelihood of the Box-Cox transformation.
///
/// # Errors
/// As [`boxcox_transform`].
pub fn boxcox_llf(lmb: f64, data: &[f64]) -> Result<f64> {
    let y = boxcox_transform(data, lmb)?;
    let logdata: f64 = data.iter().map(|v| v.ln()).sum();
    Ok((lmb - 1.0) * logdata - data.len() as f64 / 2.0 * var(&y, 0).ln())
}

/// `scipy.stats.boxcox(x)`: the transformed data and the `lmbda` that maximises the log-likelihood.
///
/// # Errors
/// As [`boxcox_transform`].
pub fn boxcox(x: &[f64]) -> Result<(Vec<f64>, f64)> {
    let mut failed = false;
    let r = brent(
        |l| match boxcox_llf(l, x) {
            Ok(v) => -v,
            Err(_) => {
                failed = true;
                f64::NAN
            }
        },
        Brack::Pair(-2.0, 2.0),
        1.48e-8,
        500,
    )?;
    if failed {
        return Err(value_error("Data must be positive."));
    }
    Ok((boxcox_transform(x, r.x)?, r.x))
}

/// `scipy.stats.yeojohnson(x, lmbda)` for a given `lmbda`.
#[must_use]
pub fn yeojohnson_transform(x: &[f64], lmbda: f64) -> Vec<f64> {
    x.iter()
        .map(|&v| {
            if v >= 0.0 {
                if lmbda == 0.0 {
                    v.ln_1p()
                } else {
                    (lmbda * v.ln_1p()).exp_m1() / lmbda
                }
            } else if lmbda == 2.0 {
                -(-v).ln_1p()
            } else {
                -((2.0 - lmbda) * (-v).ln_1p()).exp_m1() / (2.0 - lmbda)
            }
        })
        .collect()
}

/// `scipy.stats.yeojohnson_llf(lmb, data)`.
#[must_use]
pub fn yeojohnson_llf(lmb: f64, data: &[f64]) -> f64 {
    let y = yeojohnson_transform(data, lmb);
    let s: f64 = data.iter().map(|v| v.signum() * v.abs().ln_1p()).sum();
    -(data.len() as f64) / 2.0 * var(&y, 0).ln() + (lmb - 1.0) * s
}

/// `scipy.stats.yeojohnson(x)`: the transformed data and the maximum-likelihood `lmbda`.
///
/// # Errors
/// None for valid input; the optimiser's errors otherwise.
pub fn yeojohnson(x: &[f64]) -> Result<(Vec<f64>, f64)> {
    let r = brent(
        |l| -yeojohnson_llf(l, x),
        Brack::Pair(-2.0, 2.0),
        1.48e-8,
        500,
    )?;
    Ok((yeojohnson_transform(x, r.x), r.x))
}

/// `scipy.stats.sigmaclip(a, low, high)`: the values kept, and the lower and upper limits of the last pass.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn sigmaclip(a: &[f64], low: f64, high: f64) -> Result<(Vec<f64>, f64, f64)> {
    if a.is_empty() {
        return Err(value_error("empty input"));
    }
    let mut c = a.to_vec();
    loop {
        let (m, s) = (mean(&c), var(&c, 0).sqrt());
        let (lo, hi) = (m - s * low, m + s * high);
        let size = c.len();
        c.retain(|v| *v >= lo && *v <= hi);
        if c.len() == size {
            return Ok((c, lo, hi));
        }
    }
}

/// `scipy.stats.zmap(scores, compare, ddof)`.
#[must_use]
pub fn zmap(scores: &[f64], compare: &[f64], ddof: usize) -> Vec<f64> {
    let (m, s) = (mean(compare), var(compare, ddof).sqrt());
    scores.iter().map(|v| (v - m) / s).collect()
}

/// The result of [`cumfreq`] and [`relfreq`].
#[derive(Clone, Debug, PartialEq)]
pub struct BinnedFreq {
    /// The counts (cumulative or relative).
    pub values: Vec<f64>,
    /// The lower edge of the first bin.
    pub lowerlimit: f64,
    /// The width of a bin.
    pub binsize: f64,
    /// The number of values outside the bins.
    pub extrapoints: usize,
}

/// `numpy.linspace(lo, hi, n + 1)`.
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let step = (hi - lo) / n as f64;
    let mut v: Vec<f64> = (0..=n).map(|i| lo + i as f64 * step).collect();
    v[n] = hi;
    v
}

/// The bin of `v` among the sorted `edges` (the last bin is closed), as `numpy.histogram` assigns it.
fn bin_of(v: f64, edges: &[f64]) -> Option<usize> {
    let n = edges.len() - 1;
    if v < edges[0] || v > edges[n] {
        return None;
    }
    let mut k = (((v - edges[0]) / (edges[n] - edges[0])) * n as f64) as usize;
    k = k.min(n - 1);
    if v < edges[k] {
        k -= 1;
    } else if v >= edges[k + 1] && k != n - 1 {
        k += 1;
    }
    Some(k)
}

fn histogram(a: &[f64], numbins: usize) -> Result<BinnedFreq> {
    if a.is_empty() || numbins == 0 {
        return Err(value_error("need data and at least one bin"));
    }
    let (lo, hi) = a
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
            (l.min(v), h.max(v))
        });
    let s = if numbins > 1 {
        (hi - lo) / (numbins as f64 - 1.0)
    } else {
        1.0
    };
    let (lower, upper) = (lo - s / 2.0, hi + s / 2.0);
    let width = (upper - lower) / numbins as f64;
    let edges = linspace(lower, upper, numbins);
    let mut counts = vec![0.0; numbins];
    let mut extra = 0;
    for &v in a {
        match bin_of(v, &edges) {
            Some(k) => counts[k] += 1.0,
            None => extra += 1,
        }
    }
    Ok(BinnedFreq {
        values: counts,
        lowerlimit: lower,
        binsize: width,
        extrapoints: extra,
    })
}

/// `scipy.stats.cumfreq(a, numbins)`.
///
/// # Errors
/// `ValueError` for no data or no bins.
pub fn cumfreq(a: &[f64], numbins: usize) -> Result<BinnedFreq> {
    let mut h = histogram(a, numbins)?;
    let mut run = 0.0;
    for v in &mut h.values {
        run += *v;
        *v = run;
    }
    Ok(h)
}

/// `scipy.stats.relfreq(a, numbins)`.
///
/// # Errors
/// As [`cumfreq`].
pub fn relfreq(a: &[f64], numbins: usize) -> Result<BinnedFreq> {
    let mut h = histogram(a, numbins)?;
    let n = a.len() as f64;
    for v in &mut h.values {
        *v /= n;
    }
    Ok(h)
}

/// The statistic of [`binned_statistic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinStat {
    /// The mean of the values in the bin.
    Mean,
    /// The sum.
    Sum,
    /// The number of values.
    Count,
    /// The median.
    Median,
    /// The standard deviation.
    Std,
    /// The minimum.
    Min,
    /// The maximum.
    Max,
}

/// `scipy.stats.binned_statistic(x, values, statistic, bins)` with `bins` equal-width bins over the range of `x`: the statistic per
/// bin (NaN for an empty bin, except 0 for `Count` and `Sum`), the bin edges, and the 1-based bin number of each value.
///
/// # Errors
/// `ValueError` for mismatched lengths, no data or no bins.
pub fn binned_statistic(
    x: &[f64],
    values: &[f64],
    statistic: BinStat,
    bins: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<usize>)> {
    if x.len() != values.len() || x.is_empty() || bins == 0 {
        return Err(value_error(
            "x and values must match and be non-empty, with at least one bin",
        ));
    }
    let (lo, hi) = x
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
            (l.min(v), h.max(v))
        });
    let edges = linspace(lo, hi, bins);
    let number: Vec<usize> = x
        .iter()
        .map(|&v| {
            // the number of edges at or below v; the right-most edge belongs to the last bin
            let k = edges.partition_point(|&e| e <= v);
            if v == edges[bins] { bins } else { k }
        })
        .collect();
    let mut groups: Vec<Vec<f64>> = vec![Vec::new(); bins];
    for (k, v) in number.iter().zip(values) {
        if *k >= 1 && *k <= bins {
            groups[k - 1].push(*v);
        }
    }
    let stat = groups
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
    Ok((stat, edges, number))
}
