//! More hypothesis tests of `scipy.stats`: `anderson` (normal and exponential), `epps_singleton_2samp`, `median_test`,
//! `quantile_test`, `cramervonmises` and `chatterjeexi`.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use std::f64::consts::PI;

use num_rs::ndarray::NdArray;

use super::describe::{RankMethod, iqr, mean, median, rankdata, std};
use super::discrete::{Binom, FrozenDiscrete};
use super::dist::{Chi2, Expon, Frozen, Norm};
use super::tests::{Alternative, TestResult, chi2_contingency};
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The distribution tested by [`anderson`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AndersonDist {
    /// Normal.
    Norm,
    /// Exponential.
    Expon,
}

/// The result of [`anderson`].
#[derive(Clone, Debug, PartialEq)]
pub struct AndersonResult {
    /// The Anderson-Darling statistic.
    pub statistic: f64,
    /// The critical values at the significance levels.
    pub critical_values: Vec<f64>,
    /// The significance levels, in percent.
    pub significance_level: Vec<f64>,
    /// The p-value interpolated from the critical values (`method='interpolate'`).
    pub pvalue: f64,
}

/// numpy's `around(x, 3)` (half to even).
fn round3(x: f64) -> f64 {
    (x * 1000.0).round_ties_even() / 1000.0
}

/// `scipy.stats.anderson(x, dist)` with the parameters fitted from the sample; the p-value is `method='interpolate'`.
///
/// # Errors
/// `ValueError` for fewer than two values.
pub fn anderson(x: &[f64], dist: AndersonDist) -> Result<AndersonResult> {
    let n = x.len();
    if n < 2 {
        return Err(value_error("need at least two observations"));
    }
    let mut y = x.to_vec();
    y.sort_by(f64::total_cmp);
    let nf = n as f64;
    let xbar = mean(x);
    let (logcdf, logsf, avals, sig, shrink): (Vec<f64>, Vec<f64>, [f64; 5], [f64; 5], f64) =
        match dist {
            AndersonDist::Norm => {
                let s = std(x, 1);
                let d = Frozen::new(Norm, 0.0, 1.0);
                let w: Vec<f64> = y.iter().map(|v| (v - xbar) / s).collect();
                (
                    w.iter().map(|v| d.logcdf(*v)).collect(),
                    w.iter().map(|v| d.logsf(*v)).collect(),
                    [0.561, 0.631, 0.752, 0.873, 1.035],
                    [15.0, 10.0, 5.0, 2.5, 1.0],
                    1.0 + 0.75 / nf + 2.25 / nf / nf,
                )
            }
            AndersonDist::Expon => {
                let d = Frozen::new(Expon, 0.0, 1.0);
                let w: Vec<f64> = y.iter().map(|v| v / xbar).collect();
                (
                    w.iter().map(|v| d.logcdf(*v)).collect(),
                    w.iter().map(|v| d.logsf(*v)).collect(),
                    [0.916, 1.062, 1.321, 1.591, 1.959],
                    [15.0, 10.0, 5.0, 2.5, 1.0],
                    1.0 + 0.6 / nf,
                )
            }
        };
    let critical: Vec<f64> = avals.iter().map(|a| round3(a / shrink)).collect();
    let a2 = -nf
        - (0..n)
            .map(|i| (2.0 * (i + 1) as f64 - 1.0) / nf * (logcdf[i] + logsf[n - 1 - i]))
            .sum::<f64>();
    // np.interp(A2, critical, sig / 100): the critical values ascend, the levels descend
    let levels: Vec<f64> = sig.iter().map(|s| s / 100.0).collect();
    let pvalue = if a2 <= critical[0] {
        levels[0]
    } else if a2 >= critical[critical.len() - 1] {
        levels[levels.len() - 1]
    } else {
        let k = critical.partition_point(|c| *c <= a2) - 1;
        levels[k]
            + (levels[k + 1] - levels[k]) * (a2 - critical[k]) / (critical[k + 1] - critical[k])
    };
    Ok(AndersonResult {
        statistic: a2,
        critical_values: critical,
        significance_level: sig.to_vec(),
        pvalue,
    })
}

fn cov_rows(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = rows[0].len() as f64;
    let means: Vec<f64> = rows.iter().map(|r| r.iter().sum::<f64>() / n).collect();
    (0..rows.len())
        .map(|i| {
            (0..rows.len())
                .map(|j| {
                    rows[i]
                        .iter()
                        .zip(&rows[j])
                        .map(|(a, b)| (a - means[i]) * (b - means[j]))
                        .sum::<f64>()
                        / (n - 1.0)
                })
                .collect()
        })
        .collect()
}

/// `scipy.stats.epps_singleton_2samp(x, y, t)`.
///
/// # Errors
/// `ValueError` for samples of fewer than 5 values or a non-positive `t`.
pub fn epps_singleton_2samp(x: &[f64], y: &[f64], t: &[f64]) -> Result<TestResult> {
    let (nx, ny) = (x.len(), y.len());
    if nx < 5 || ny < 5 {
        return Err(value_error("x and y should have at least 5 elements"));
    }
    if t.iter().any(|v| *v <= 0.0) {
        return Err(value_error("t must contain positive elements only."));
    }
    let n = (nx + ny) as f64;
    let all: Vec<f64> = x.iter().chain(y).copied().collect();
    let sigma = iqr(&all, (25.0, 75.0), 1.0) / 2.0;
    let build = |data: &[f64]| -> Vec<Vec<f64>> {
        let mut rows: Vec<Vec<f64>> = t
            .iter()
            .map(|ti| data.iter().map(|v| (ti / sigma * v).cos()).collect())
            .collect();
        rows.extend(t.iter().map(|ti| {
            data.iter()
                .map(|v| (ti / sigma * v).sin())
                .collect::<Vec<f64>>()
        }));
        rows
    };
    let (gx, gy) = (build(x), build(y));
    let (cx, cy) = (cov_rows(&gx), cov_rows(&gy));
    let m = gx.len();
    let est: Vec<f64> = (0..m * m)
        .map(|k| {
            let (i, j) = (k / m, k % m);
            n / nx as f64 * cx[i][j] * (nx as f64 - 1.0) / nx as f64
                + n / ny as f64 * cy[i][j] * (ny as f64 - 1.0) / ny as f64
        })
        .collect();
    let est = NdArray::from_vec(est, &[m, m])?;
    let (inv, _) = crate::linalg::pinv(&est, None, None)?;
    let sv = crate::linalg::svdvals(&inv)?.to_vec();
    let tol = sv.iter().copied().fold(0.0, f64::max) * m as f64 * f64::EPSILON;
    let rank = sv.iter().filter(|s| **s > tol).count();
    let g_diff: Vec<f64> = (0..m)
        .map(|i| gx[i].iter().sum::<f64>() / nx as f64 - gy[i].iter().sum::<f64>() / ny as f64)
        .collect();
    let invv = inv.to_vec();
    let mut w = 0.0;
    for i in 0..m {
        for j in 0..m {
            w += g_diff[i] * invv[i * m + j] * g_diff[j];
        }
    }
    w *= n;
    if nx.max(ny) < 25 {
        w *= 1.0 / (1.0 + n.powf(-0.45) + 10.1 * ((nx as f64).powf(-1.7) + (ny as f64).powf(-1.7)));
    }
    let p = Frozen::new(Chi2 { df: rank as f64 }, 0.0, 1.0).sf(w);
    Ok(TestResult {
        statistic: w,
        pvalue: p,
    })
}

/// How `median_test` treats values equal to the grand median.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MedianTies {
    /// Count them below the median (the default).
    #[default]
    Below,
    /// Count them above.
    Above,
    /// Leave them out.
    Ignore,
}

/// The result of [`median_test`].
#[derive(Clone, Debug, PartialEq)]
pub struct MedianTest {
    /// The chi-square statistic.
    pub statistic: f64,
    /// The p-value.
    pub pvalue: f64,
    /// The median of all the values.
    pub median: f64,
    /// The contingency table: counts above (row 0) and not above (row 1) the median, per sample.
    pub table: Vec<Vec<f64>>,
}

/// `scipy.stats.median_test(*samples, ties, correction)` with Pearson's statistic.
///
/// # Errors
/// `ValueError` for fewer than two samples, an empty sample, or all values on one side of the median.
pub fn median_test(samples: &[&[f64]], ties: MedianTies, correction: bool) -> Result<MedianTest> {
    if samples.len() < 2 {
        return Err(value_error("median_test requires two or more samples."));
    }
    if let Some(k) = samples.iter().position(|s| s.is_empty()) {
        return Err(value_error(format!(
            "Sample {} is empty. All samples must contain at least one value.",
            k + 1
        )));
    }
    let all: Vec<f64> = samples.iter().flat_map(|s| s.iter().copied()).collect();
    let gm = median(&all);
    let mut table = vec![vec![0.0; samples.len()]; 2];
    for (k, s) in samples.iter().enumerate() {
        let above = s.iter().filter(|v| **v > gm).count();
        let below = s.iter().filter(|v| **v < gm).count();
        let equal = s.len() - above - below;
        table[0][k] += above as f64;
        table[1][k] += below as f64;
        match ties {
            MedianTies::Below => table[1][k] += equal as f64,
            MedianTies::Above => table[0][k] += equal as f64,
            MedianTies::Ignore => {}
        }
    }
    if table[0].iter().sum::<f64>() == 0.0 {
        return Err(value_error(format!(
            "All values are below the grand median ({gm})."
        )));
    }
    if table[1].iter().sum::<f64>() == 0.0 {
        return Err(value_error(format!(
            "All values are above the grand median ({gm})."
        )));
    }
    if let Some(k) = (0..samples.len()).find(|&k| table[0][k] == 0.0 && table[1][k] == 0.0) {
        return Err(value_error(format!(
            "All values in sample {} are equal to the grand median ({gm}), so they are ignored, resulting in an empty sample.",
            k + 1
        )));
    }
    let c = chi2_contingency(&table, correction)?;
    Ok(MedianTest {
        statistic: c.statistic,
        pvalue: c.pvalue,
        median: gm,
        table,
    })
}

/// The result of [`quantile_test`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantileTest {
    /// The statistic: the count of observations at or below (type 1) or below (type 2) `q`.
    pub statistic: f64,
    /// 1 for the count of observations less than or equal to `q`, 2 for the count less than `q`.
    pub statistic_type: f64,
    /// The p-value.
    pub pvalue: f64,
}

/// `scipy.stats.quantile_test(x, q, p, alternative)`: whether `q` is the `p`-th quantile of the population.
///
/// # Errors
/// `ValueError` for `p` outside `[0, 1]`.
pub fn quantile_test(x: &[f64], q: f64, p: f64, alternative: Alternative) -> Result<QuantileTest> {
    if !(0.0..=1.0).contains(&p) {
        return Err(value_error("`p` must be a float strictly between 0 and 1."));
    }
    let t1 = x.iter().filter(|v| **v <= q).count() as f64;
    let t2 = x.iter().filter(|v| **v < q).count() as f64;
    let y = FrozenDiscrete::new(
        Binom {
            n: x.len() as f64,
            p,
        },
        0.0,
    );
    Ok(match alternative {
        Alternative::Less => QuantileTest {
            statistic: t2,
            statistic_type: 2.0,
            pvalue: y.sf(t2 - 1.0),
        },
        Alternative::Greater => QuantileTest {
            statistic: t1,
            statistic_type: 1.0,
            pvalue: y.cdf(t1),
        },
        Alternative::TwoSided => {
            let (a, b) = (y.cdf(t1), y.sf(t2 - 1.0));
            let pvalue = (2.0 * a.min(b)).clamp(0.0, 1.0);
            if a > b {
                QuantileTest {
                    statistic: t2,
                    statistic_type: 2.0,
                    pvalue,
                }
            } else {
                QuantileTest {
                    statistic: t1,
                    statistic_type: 1.0,
                    pvalue,
                }
            }
        }
    })
}

fn cvm_cdf_inf(x: f64) -> f64 {
    let mut tot = 0.0;
    let mut k = 0.0_f64;
    loop {
        let u = (sp::gammaln(k + 0.5) - sp::gammaln(k + 1.0)).exp() / (PI.powf(1.5) * x.sqrt());
        let y = 4.0 * k + 1.0;
        let q = y * y / (16.0 * x);
        let z = u * y.sqrt() * (-q).exp() * sp::kv(0.25, q);
        tot += z;
        if z.abs() < 1e-7 {
            return tot;
        }
        k += 1.0;
    }
}

fn cvm_psi1_mod(x: f64) -> f64 {
    let ed2 = |y: f64| {
        let z = y * y / 4.0;
        (-z).exp() * (y / 2.0).powf(1.5) * (sp::kv(0.25, z) + sp::kv(0.75, z)) / PI.sqrt()
    };
    let ed3 = |y: f64| {
        let z = y * y / 4.0;
        (-z).exp() / PI.sqrt()
            * (y / 2.0).powf(2.5)
            * (2.0 * sp::kv(0.25, z) + 3.0 * sp::kv(0.75, z) - sp::kv(1.25, z))
    };
    let ak = |k: f64| {
        let m = 2.0 * k + 1.0;
        let sx = 2.0 * x.sqrt();
        let (y1, y2) = (x.powf(0.75), x.powf(1.25));
        let (g1, g2) = (sp::gamma(k + 0.5), sp::gamma(k + 1.5));
        let e1 = m * g1 * ed2((4.0 * k + 3.0) / sx) / (9.0 * y1);
        let e2 = g1 * ed3((4.0 * k + 1.0) / sx) / (72.0 * y2);
        let e3 = 2.0 * (m + 2.0) * g2 * ed3((4.0 * k + 5.0) / sx) / (12.0 * y2);
        let e4 = 7.0 * m * g1 * ed2((4.0 * k + 1.0) / sx) / (144.0 * y1);
        let e5 = 7.0 * m * g1 * ed2((4.0 * k + 5.0) / sx) / (144.0 * y1);
        e1 + e2 + e3 + e4 + e5
    };
    let mut tot = 0.0;
    let mut k = 0.0_f64;
    loop {
        let z = -ak(k) / (PI * sp::gamma(k + 1.0));
        tot += z;
        if z.abs() < 1e-7 {
            return tot;
        }
        k += 1.0;
    }
}

fn cvm_cdf(x: f64, n: f64) -> f64 {
    if x >= n / 3.0 {
        1.0
    } else if 1.0 / (12.0 * n) < x {
        cvm_cdf_inf(x) * (1.0 + 1.0 / (12.0 * n)) + cvm_psi1_mod(x) / n
    } else {
        0.0
    }
}

/// `scipy.stats.cramervonmises(rvs, cdf)`: the Cramer-von Mises test against the distribution function `cdf`.
///
/// # Errors
/// `ValueError` for fewer than two observations.
pub fn cramervonmises(rvs: &[f64], cdf: impl Fn(f64) -> f64) -> Result<TestResult> {
    let n = rvs.len();
    if n <= 1 {
        return Err(value_error(
            "The sample must contain at least two observations.",
        ));
    }
    let mut vals = rvs.to_vec();
    vals.sort_by(f64::total_cmp);
    let nf = n as f64;
    let w = 1.0 / (12.0 * nf)
        + vals
            .iter()
            .enumerate()
            .map(|(i, v)| ((2.0 * (i + 1) as f64 - 1.0) / (2.0 * nf) - cdf(*v)).powi(2))
            .sum::<f64>();
    let p = (1.0 - cvm_cdf(w, nf)).max(0.0);
    Ok(TestResult {
        statistic: w,
        pvalue: p,
    })
}

/// `scipy.stats.chatterjeexi(x, y, y_continuous)` with the asymptotic p-value: Chatterjee's rank correlation.
///
/// # Errors
/// `ValueError` for unequal lengths or fewer than two pairs.
pub fn chatterjeexi(x: &[f64], y: &[f64], y_continuous: bool) -> Result<TestResult> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(value_error(
            "x and y must have the same length, at least two",
        ));
    }
    let n = x.len();
    let nf = n as f64;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let ys: Vec<f64> = order.iter().map(|&i| y[i]).collect();
    let r = rankdata(&ys, RankMethod::Max);
    let neg: Vec<f64> = ys.iter().map(|v| -v).collect();
    let l = rankdata(&neg, RankMethod::Max);
    let num: f64 = r.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let xi = if y_continuous {
        1.0 - 3.0 * num / (nf * nf - 1.0)
    } else {
        1.0 - nf * num / (2.0 * l.iter().map(|li| (nf - li) * li).sum::<f64>())
    };
    let std = if y_continuous {
        (2.0_f64 / 5.0).sqrt() / nf.sqrt()
    } else {
        let mut u = r.clone();
        u.sort_by(f64::total_cmp);
        let mut v = Vec::with_capacity(n);
        let mut acc = 0.0;
        for t in &u {
            acc += t;
            v.push(acc);
        }
        let idx = |i: usize| (i + 1) as f64;
        let an = (0..n)
            .map(|i| (2.0 * nf - 2.0 * idx(i) + 1.0) * u[i] * u[i])
            .sum::<f64>()
            / nf.powi(4);
        let bn = (0..n)
            .map(|i| (v[i] + (nf - idx(i)) * u[i]).powi(2))
            .sum::<f64>()
            / nf.powi(5);
        let cn = (0..n)
            .map(|i| (2.0 * nf - 2.0 * idx(i) + 1.0) * u[i])
            .sum::<f64>()
            / nf.powi(3);
        let dn = l.iter().map(|li| li * (nf - li)).sum::<f64>() / nf.powi(3);
        ((an - 2.0 * bn + cn * cn) / (dn * dn)).sqrt() / nf.sqrt()
    };
    let p = Frozen::new(Norm, 0.0, 1.0).sf(xi / std);
    Ok(TestResult {
        statistic: xi,
        pvalue: p,
    })
}
