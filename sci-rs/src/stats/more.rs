//! More hypothesis tests and helpers of `scipy.stats`: `alexandergovern`, `brunnermunzel`, `combine_pvalues`,
//! `false_discovery_control`, `obrientransform`, `gzscore`, `expectile`, `directional_stats` and `differential_entropy`.

use super::describe::{RankMethod, mean, rankdata, var, zscore};
use super::dist::{Beta, Chi2, Frozen, Norm, StudentT};
use super::tests::{Alternative, TestResult};
use crate::optimize::brentq;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The p-value of `x` under a symmetric (or one-sided) null, as SciPy's `_get_pvalue` gives it.
fn pvalue(cdf: f64, sf: f64, alternative: Alternative) -> f64 {
    match alternative {
        Alternative::Greater => sf,
        Alternative::Less => cdf,
        Alternative::TwoSided => (2.0 * cdf.min(sf)).min(1.0),
    }
}

/// `scipy.stats.alexandergovern(*samples)`: the Alexander-Govern test of equal means under unequal variances.
///
/// # Errors
/// `ValueError` for fewer than two groups or a group of fewer than two values.
pub fn alexandergovern(groups: &[&[f64]]) -> Result<TestResult> {
    if groups.len() < 2 {
        return Err(value_error("At least two samples are required."));
    }
    if groups.iter().any(|g| g.len() < 2) {
        return Err(value_error(
            "Each sample must have at least two observations.",
        ));
    }
    let means: Vec<f64> = groups.iter().map(|g| mean(g)).collect();
    let se2: Vec<f64> = groups.iter().map(|g| var(g, 1) / g.len() as f64).collect();
    let inv: Vec<f64> = se2.iter().map(|v| 1.0 / v).collect();
    let tot: f64 = inv.iter().sum();
    let var_w: f64 = inv.iter().zip(&means).map(|(w, m)| w / tot * m).sum();
    let mut a_stat = 0.0;
    for (i, g) in groups.iter().enumerate() {
        let eps = f64::EPSILON;
        let se = se2[i].sqrt();
        let t = if se <= (eps * means[i]).abs() {
            f64::NAN
        } else {
            (means[i] - var_w) / se
        };
        let v = g.len() as f64 - 1.0;
        let a = v - 0.5;
        let b = 48.0 * a * a;
        let c = (a * (t * t / v).ln_1p()).sqrt();
        let z = c + (c.powi(3) + 3.0 * c) / b
            - (4.0 * c.powi(7) + 33.0 * c.powi(5) + 240.0 * c.powi(3) + 855.0 * c)
                / (b * b * 10.0 + 8.0 * b * c.powi(4) + 1000.0 * b);
        a_stat += z * z;
    }
    let p = Frozen::new(
        Chi2 {
            df: groups.len() as f64 - 1.0,
        },
        0.0,
        1.0,
    )
    .sf(a_stat);
    Ok(TestResult {
        statistic: a_stat,
        pvalue: p,
    })
}

/// `scipy.stats.brunnermunzel(x, y, alternative, distribution)`: the Brunner-Munzel test; the `t` reference when `normal` is false.
///
/// # Errors
/// `ValueError` for samples shorter than two values.
pub fn brunnermunzel(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    normal: bool,
) -> Result<TestResult> {
    let (nx, ny) = (x.len() as f64, y.len() as f64);
    if x.len() < 2 || y.len() < 2 {
        return Err(value_error("each sample needs at least two values"));
    }
    let all: Vec<f64> = x.iter().chain(y).copied().collect();
    let rc = rankdata(&all, RankMethod::Average);
    let (rcx, rcy) = rc.split_at(x.len());
    let (rx, ry) = (
        rankdata(x, RankMethod::Average),
        rankdata(y, RankMethod::Average),
    );
    let (mcx, mcy) = (mean(rcx), mean(rcy));
    let (mx, my) = (mean(&rx), mean(&ry));
    let sx = rcx
        .iter()
        .zip(&rx)
        .map(|(c, r)| (c - r - mcx + mx).powi(2))
        .sum::<f64>()
        / (nx - 1.0);
    let sy = rcy
        .iter()
        .zip(&ry)
        .map(|(c, r)| (c - r - mcy + my).powi(2))
        .sum::<f64>()
        / (ny - 1.0);
    let wbfn = nx * ny * (mcy - mcx) / ((nx + ny) * (nx * sx + ny * sy).sqrt());
    let p = if normal {
        let d = Frozen::new(Norm, 0.0, 1.0);
        pvalue(d.cdf(-wbfn), d.sf(-wbfn), alternative)
    } else {
        let num = (nx * sx + ny * sy).powi(2);
        let den = (nx * sx).powi(2) / (nx - 1.0) + (ny * sy).powi(2) / (ny - 1.0);
        let d = Frozen::new(StudentT { df: num / den }, 0.0, 1.0);
        pvalue(d.cdf(-wbfn), d.sf(-wbfn), alternative)
    };
    Ok(TestResult {
        statistic: wbfn,
        pvalue: p,
    })
}

/// The method of [`combine_pvalues`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombineMethod {
    /// Fisher's.
    Fisher,
    /// Pearson's.
    Pearson,
    /// Mudholkar and George's.
    MudholkarGeorge,
    /// Tippett's.
    Tippett,
    /// Stouffer's (with optional weights).
    Stouffer,
}

/// `scipy.stats.combine_pvalues(pvalues, method, weights)`.
///
/// # Errors
/// `ValueError` for an empty input or weights of the wrong length.
pub fn combine_pvalues(
    pvalues: &[f64],
    method: CombineMethod,
    weights: Option<&[f64]>,
) -> Result<TestResult> {
    let n = pvalues.len() as f64;
    if pvalues.is_empty() {
        return Err(value_error("no p-values"));
    }
    if weights.is_some_and(|w| w.len() != pvalues.len()) {
        return Err(value_error("weights must match pvalues"));
    }
    let (statistic, p) = match method {
        CombineMethod::Fisher => {
            let s = -2.0 * pvalues.iter().map(|p| p.ln()).sum::<f64>();
            (s, Frozen::new(Chi2 { df: 2.0 * n }, 0.0, 1.0).sf(s))
        }
        CombineMethod::Pearson => {
            let s = 2.0 * pvalues.iter().map(|p| (-p).ln_1p()).sum::<f64>();
            (s, Frozen::new(Chi2 { df: 2.0 * n }, 0.0, 1.0).cdf(-s))
        }
        CombineMethod::MudholkarGeorge => {
            let s = pvalues.iter().map(|p| -p.ln() + (-p).ln_1p()).sum::<f64>();
            let nu = 5.0 * n + 4.0;
            let z = s * (3.0 / n).sqrt() / std::f64::consts::PI * (nu / (nu - 2.0)).sqrt();
            (s, Frozen::new(StudentT { df: nu }, 0.0, 1.0).sf(z))
        }
        CombineMethod::Tippett => {
            let s = pvalues.iter().copied().fold(f64::INFINITY, f64::min);
            (s, Frozen::new(Beta { a: 1.0, b: n }, 0.0, 1.0).cdf(s))
        }
        CombineMethod::Stouffer => {
            let norm = Frozen::new(Norm, 0.0, 1.0);
            let w: Vec<f64> = weights.map_or_else(|| vec![1.0; pvalues.len()], <[f64]>::to_vec);
            let s = w
                .iter()
                .zip(pvalues)
                .map(|(w, p)| w * norm.isf(*p))
                .sum::<f64>()
                / w.iter().map(|v| v * v).sum::<f64>().sqrt();
            (s, norm.sf(s))
        }
    };
    Ok(TestResult {
        statistic,
        pvalue: p,
    })
}

/// `scipy.stats.false_discovery_control(ps, method)`: Benjamini-Hochberg (or Benjamini-Yekutieli when `by`) adjusted p-values.
///
/// # Errors
/// `ValueError` unless every p-value lies in `[0, 1]`.
pub fn false_discovery_control(ps: &[f64], by: bool) -> Result<Vec<f64>> {
    if ps.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(value_error("All values in `ps` must lie between 0. and 1."));
    }
    let m = ps.len();
    if m <= 1 {
        return Ok(ps.to_vec());
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| ps[a].total_cmp(&ps[b]));
    let harmonic: f64 = if by {
        (1..=m).map(|i| 1.0 / i as f64).sum()
    } else {
        1.0
    };
    let mut adj: Vec<f64> = order
        .iter()
        .enumerate()
        .map(|(i, &k)| ps[k] * (m as f64 / (i + 1) as f64) * harmonic)
        .collect();
    for i in (0..m - 1).rev() {
        adj[i] = adj[i].min(adj[i + 1]);
    }
    let mut out = vec![0.0; m];
    for (i, &k) in order.iter().enumerate() {
        out[k] = adj[i].clamp(0.0, 1.0);
    }
    Ok(out)
}

/// `scipy.stats.obrientransform(*samples)`: the O'Brien transform of each sample, for a test of equal variances.
#[must_use]
pub fn obrientransform(groups: &[&[f64]]) -> Vec<Vec<f64>> {
    groups
        .iter()
        .map(|a| {
            let n = a.len() as f64;
            let mu = mean(a);
            let sumsq: f64 = a.iter().map(|v| (v - mu).powi(2)).sum();
            a.iter()
                .map(|v| ((n - 1.5) * n * (v - mu).powi(2) - 0.5 * sumsq) / ((n - 1.0) * (n - 2.0)))
                .collect()
        })
        .collect()
}

/// `scipy.stats.gzscore(a, ddof)`: the z-scores of the logarithms (the geometric z-score).
#[must_use]
pub fn gzscore(a: &[f64], ddof: usize) -> Vec<f64> {
    let logs: Vec<f64> = a.iter().map(|v| v.ln()).collect();
    zscore(&logs, ddof)
}

/// `scipy.stats.expectile(a, alpha, weights)`: the `alpha`-expectile, the root of the asymmetric first-order condition.
///
/// # Errors
/// `ValueError` for an empty input, `alpha` outside `[0, 1]` or weights of the wrong length.
pub fn expectile(a: &[f64], alpha: f64, weights: Option<&[f64]>) -> Result<f64> {
    if !(0.0..=1.0).contains(&alpha) {
        return Err(value_error(
            "The expectile level alpha must be in the range [0, 1].",
        ));
    }
    if a.is_empty() || weights.is_some_and(|w| w.len() != a.len()) {
        return Err(value_error("a must be non-empty and weights must match it"));
    }
    let w: Vec<f64> = weights.map_or_else(|| vec![1.0; a.len()], <[f64]>::to_vec);
    let wsum: f64 = w.iter().sum();
    let g = |t: f64| -> f64 {
        a.iter()
            .zip(&w)
            .map(|(ai, wi)| wi * (f64::from(u8::from(*ai <= t)) - alpha).abs() * (t - ai))
            .sum::<f64>()
            / wsum
    };
    let (lo, hi) = a
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
            (l.min(v), h.max(v))
        });
    if lo == hi {
        return Ok(lo);
    }
    Ok(brentq(g, lo, hi, 1e-14, 4.0 * f64::EPSILON, 200)?.root)
}

/// `scipy.stats.directional_stats(samples)`: the mean direction (a unit vector) and the mean resultant length of the rows
/// (each normalised first).
///
/// # Errors
/// `ValueError` for no rows or rows of unequal length.
pub fn directional_stats(samples: &[Vec<f64>]) -> Result<(Vec<f64>, f64)> {
    let d = samples.first().map_or(0, Vec::len);
    if d == 0 || samples.iter().any(|r| r.len() != d) {
        return Err(value_error("samples must be a non-empty rectangular array"));
    }
    let mut mu = vec![0.0; d];
    for r in samples {
        let norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        for (m, v) in mu.iter_mut().zip(r) {
            *m += v / norm;
        }
    }
    for m in &mut mu {
        *m /= samples.len() as f64;
    }
    let len = mu.iter().map(|v| v * v).sum::<f64>().sqrt();
    Ok((mu.iter().map(|v| v / len).collect(), len))
}

/// The estimator of [`differential_entropy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntropyMethod {
    /// Vasicek's.
    Vasicek,
    /// Van Es's.
    VanEs,
}

/// `scipy.stats.differential_entropy(values, window_length, base, method)` for the Vasicek and Van Es estimators; a `window_length`
/// of `None` takes `floor(sqrt(n) + 0.5)`.
///
/// # Errors
/// `ValueError` unless `2 <= 2 * window_length < n`, or for a non-positive `base`.
pub fn differential_entropy(
    values: &[f64],
    window_length: Option<usize>,
    base: Option<f64>,
    method: EntropyMethod,
) -> Result<f64> {
    let n = values.len();
    let m = window_length.unwrap_or_else(|| ((n as f64).sqrt() + 0.5).floor() as usize);
    if m < 1 || 2 * m >= n {
        return Err(value_error(
            "Window length must be positive and less than half the sample size.",
        ));
    }
    if base.is_some_and(|b| b <= 0.0) {
        return Err(value_error("`base` must be a positive number or `None`."));
    }
    let mut x = values.to_vec();
    x.sort_by(f64::total_cmp);
    let nf = n as f64;
    let h = match method {
        EntropyMethod::Vasicek => {
            let mut padded = vec![x[0]; m];
            padded.extend_from_slice(&x);
            padded.extend(std::iter::repeat_n(x[n - 1], m));
            (0..n)
                .map(|i| (nf / (2.0 * m as f64) * (padded[i + 2 * m] - padded[i])).ln())
                .sum::<f64>()
                / nf
        }
        EntropyMethod::VanEs => {
            let t1 = (0..n - m)
                .map(|i| ((nf + 1.0) / m as f64 * (x[i + m] - x[i])).ln())
                .sum::<f64>()
                / (nf - m as f64);
            let harmonic: f64 = (m..=n).map(|k| 1.0 / k as f64).sum();
            t1 + harmonic + (m as f64).ln() - (nf + 1.0).ln()
        }
    };
    Ok(base.map_or(h, |b| h / b.ln()))
}

/// `scipy.stats.lmoment(sample, order, standardize=True)`: the sample L-moments (`order` counts from 1; orders above the
/// sample size give NaN).
///
/// # Errors
/// `ValueError` for an empty sample or an order of zero.
pub fn lmoment(sample: &[f64], orders: &[usize], standardize: bool) -> Result<Vec<f64>> {
    let n = sample.len();
    if n == 0 {
        return Err(NumError::new(
            ErrorKind::Value,
            "`sample` must not be empty.",
        ));
    }
    if orders.contains(&0) {
        return Err(NumError::new(ErrorKind::Value, "`order` must be positive."));
    }
    let n_moments = orders.iter().copied().max().unwrap_or(4);
    let mut x = sample.to_vec();
    x.sort_by(f64::total_cmp);
    let nf = n as f64;
    let binom = crate::special::binom;
    let bk: Vec<f64> = (0..n_moments)
        .map(|r| {
            if r >= n {
                return 0.0;
            }
            let rf = r as f64;
            x.iter()
                .enumerate()
                .map(|(j, v)| binom(j as f64, rf) * v)
                .sum::<f64>()
                / binom(nf - 1.0, rf)
                / nf
        })
        .collect();
    let mut lmoms: Vec<f64> = (0..n_moments)
        .map(|r| {
            (0..n_moments)
                .map(|k| {
                    let (rf, kf) = (r as f64, k as f64);
                    let sign = if (r + k) % 2 == 0 { 1.0 } else { -1.0 };
                    let prk = if k <= r {
                        sign * binom(rf, kf) * binom(rf + kf, kf)
                    } else {
                        0.0
                    };
                    prk * bk[k]
                })
                .sum()
        })
        .collect();
    if standardize && n_moments > 2 {
        let l2 = lmoms[1];
        for v in lmoms.iter_mut().skip(2) {
            *v /= l2;
        }
    }
    for v in lmoms.iter_mut().skip(n) {
        *v = f64::NAN;
    }
    Ok(orders.iter().map(|&o| lmoms[o - 1]).collect())
}

/// `scipy.stats.spearmanrho(x, y, alternative)`: Pearson's correlation of the ranks.
///
/// # Errors
/// `ValueError` for samples of different lengths or fewer than two points.
pub fn spearmanrho(x: &[f64], y: &[f64], alternative: Alternative) -> Result<TestResult> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(NumError::new(
            ErrorKind::Value,
            "The input must have the same length, at least 2.",
        ));
    }
    let rx = rankdata(x, RankMethod::Average);
    let ry = rankdata(y, RankMethod::Average);
    let two = super::tests::pearsonr(&rx, &ry)?;
    let n = x.len();
    let r = two.statistic;
    if n == 2 {
        return Ok(TestResult {
            statistic: r,
            pvalue: 1.0,
        });
    }
    let ab = n as f64 / 2.0 - 1.0;
    let dist = Frozen::new(Beta { a: ab, b: ab }, -1.0, 2.0);
    let p = match alternative {
        Alternative::TwoSided => two.pvalue,
        Alternative::Less => dist.cdf(r),
        Alternative::Greater => dist.sf(r),
    };
    Ok(TestResult {
        statistic: r,
        pvalue: p,
    })
}
