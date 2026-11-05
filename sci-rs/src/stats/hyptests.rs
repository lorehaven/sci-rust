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

/// Which p-value `ansari` and `cramervonmises_2samp` compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoSampleMethod {
    /// Exact for small samples (and, for `ansari`, no ties), asymptotic otherwise.
    Auto,
    /// Compare against the normal (`ansari`) or limiting (`cramervonmises_2samp`) distribution.
    Asymptotic,
    /// Count the arrangements.
    Exact,
}

/// `scipy.stats.cramervonmises_2samp(x, y, method)`: the two-sample Cramer-von Mises test.
///
/// # Errors
/// `ValueError` for fewer than two observations in a sample.
pub fn cramervonmises_2samp(x: &[f64], y: &[f64], method: TwoSampleMethod) -> Result<TestResult> {
    if x.len() <= 1 || y.len() <= 1 {
        return Err(value_error(
            "x and y must contain at least two observations.",
        ));
    }
    let (nx, ny) = (x.len(), y.len());
    let method = match method {
        TwoSampleMethod::Auto if nx.max(ny) > 20 => TwoSampleMethod::Asymptotic,
        TwoSampleMethod::Auto => TwoSampleMethod::Exact,
        other => other,
    };
    let mut xs = x.to_vec();
    let mut ys = y.to_vec();
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    let mut z = xs.clone();
    z.extend_from_slice(&ys);
    let r = rankdata(&z, RankMethod::Average);
    let (nxf, nyf) = (nx as f64, ny as f64);
    let u = nxf
        * r[..nx]
            .iter()
            .enumerate()
            .map(|(i, v)| (v - (i + 1) as f64).powi(2))
            .sum::<f64>()
        + nyf
            * r[nx..]
                .iter()
                .enumerate()
                .map(|(i, v)| (v - (i + 1) as f64).powi(2))
                .sum::<f64>();
    let (k, n) = (nxf * nyf, nxf + nyf);
    let t = u / (k * n) - (4.0 * k - 1.0) / (6.0 * n);
    let p = if method == TwoSampleMethod::Exact {
        cvm_2samp_exact(u, nx, ny)
    } else {
        let et = (1.0 + 1.0 / n) / 6.0;
        let vt = (n + 1.0) * (4.0 * k * n - 3.0 * (nxf * nxf + nyf * nyf) - 2.0 * k)
            / (45.0 * n * n * 4.0 * k);
        let tn = 1.0 / 6.0 + (t - et) / (45.0 * vt).sqrt();
        if tn >= 0.003 {
            (1.0 - cvm_cdf_inf(tn)).max(0.0)
        } else {
            1.0
        }
    };
    Ok(TestResult {
        statistic: t,
        pvalue: p,
    })
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The exact p-value: the frequency table of the statistic over all lattice paths (Xiao, Gordon and Yakovlev).
fn cvm_2samp_exact(s: f64, m: usize, n: usize) -> f64 {
    use std::collections::BTreeMap;
    let lcm = m / gcd(m, n) * n;
    let (a, b) = ((lcm / m) as i128, (lcm / n) as i128);
    let mn = (m * n) as f64;
    let lcm_f = lcm as f64;
    let zeta = (lcm_f * lcm_f * (m + n) as f64 * (6.0 * s - mn * (4.0 * mn - 1.0))
        / (6.0 * mn * mn))
        .floor();
    let mut gs: Vec<BTreeMap<i128, f64>> = vec![BTreeMap::new(); m + 1];
    gs[0].insert(0, 1.0);
    for u in 0..=n {
        let mut tmp: BTreeMap<i128, f64> = BTreeMap::new();
        let mut next = Vec::with_capacity(m + 1);
        for (v, g) in gs.iter().enumerate() {
            for (key, freq) in g {
                *tmp.entry(*key).or_insert(0.0) += freq;
            }
            let res = (a * v as i128 - b * u as i128).pow(2);
            tmp = tmp.into_iter().map(|(key, f)| (key + res, f)).collect();
            next.push(tmp.clone());
        }
        gs = next;
    }
    let mut combos = 1.0_f64;
    for i in 0..m {
        combos = combos * (n + 1 + i) as f64 / (i + 1) as f64;
    }
    let hit: f64 = gs[m]
        .iter()
        .filter(|(key, _)| **key as f64 >= zeta)
        .map(|(_, f)| f)
        .sum();
    hit / combos.round()
}

/// `scipy.stats.ansari(x, y, alternative, method)`: the Ansari-Bradley test of equal scales.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn ansari(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: TwoSampleMethod,
) -> Result<TestResult> {
    let (n, m) = (x.len(), y.len());
    if n < 1 || m < 1 {
        return Err(value_error("Not enough observations."));
    }
    let big_n = n + m;
    let nf = big_n as f64;
    let mut xy = x.to_vec();
    xy.extend_from_slice(y);
    let rank = rankdata(&xy, RankMethod::Average);
    let symrank: Vec<f64> = rank.iter().map(|r| r.min(nf - r + 1.0)).collect();
    let ab: f64 = symrank[..n].iter().sum();
    let mut sorted = xy.clone();
    sorted.sort_by(f64::total_cmp);
    let repeats = sorted.windows(2).any(|w| w[0] == w[1]);
    let method = match method {
        TwoSampleMethod::Auto if m < 55 && n < 55 && !repeats => TwoSampleMethod::Exact,
        TwoSampleMethod::Auto => TwoSampleMethod::Asymptotic,
        other => other,
    };
    if method == TwoSampleMethod::Exact {
        // the frequencies of the statistic over every choice of n of the N scores
        let scores: Vec<usize> = (1..=big_n).map(|i| i.min(big_n + 1 - i)).collect();
        let top: usize = scores.iter().sum();
        let mut table = vec![vec![0.0_f64; top + 1]; n + 1];
        table[0][0] = 1.0;
        for &s in &scores {
            for j in (0..n).rev() {
                for t in (0..=top - s).rev() {
                    let c = table[j][t];
                    if c != 0.0 {
                        table[j + 1][t + s] += c;
                    }
                }
            }
        }
        let freqs = &table[n];
        let astart = freqs.iter().position(|c| *c != 0.0).unwrap_or(0);
        let freqs = &freqs[astart..];
        let total: f64 = freqs.iter().sum();
        let cdf = {
            let ind = (ab - astart as f64).ceil().max(0.0) as usize;
            freqs[..(ind + 1).min(freqs.len())].iter().sum::<f64>() / total
        };
        let sf = {
            let ind = (ab - astart as f64).floor().max(0.0) as usize;
            freqs[ind.min(freqs.len())..].iter().sum::<f64>() / total
        };
        let p = match alternative {
            Alternative::TwoSided => 2.0 * cdf.min(sf),
            Alternative::Greater => cdf,
            Alternative::Less => sf,
        };
        return Ok(TestResult {
            statistic: ab,
            pvalue: p.min(1.0),
        });
    }
    let (nn, mm) = (n as f64, m as f64);
    let mn_ab = if big_n % 2 == 1 {
        nn * (nf + 1.0).powi(2) / 4.0 / nf
    } else {
        nn * (nf + 2.0) / 4.0
    };
    let var_ab = if repeats {
        let fac: f64 = symrank.iter().map(|v| v * v).sum();
        if big_n % 2 == 1 {
            mm * nn * (16.0 * nf * fac - (nf + 1.0).powi(4)) / (16.0 * nf * nf * (nf - 1.0))
        } else {
            mm * nn * (16.0 * fac - nf * (nf + 2.0).powi(2)) / (16.0 * nf * (nf - 1.0))
        }
    } else if big_n % 2 == 1 {
        nn * mm * (nf + 1.0) * (3.0 + nf * nf) / (48.0 * nf * nf)
    } else {
        mm * nn * (nf + 2.0) * (nf - 2.0) / 48.0 / (nf - 1.0)
    };
    let z = (mn_ab - ab) / var_ab.sqrt();
    let norm = Frozen::new(Norm, 0.0, 1.0);
    let p = match alternative {
        Alternative::Greater => norm.sf(z),
        Alternative::Less => norm.cdf(z),
        Alternative::TwoSided => 2.0 * norm.sf(z.abs()),
    };
    Ok(TestResult {
        statistic: ab,
        pvalue: p.min(1.0),
    })
}

/// Which end `trim1` cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    /// The lowest values.
    Left,
    /// The highest values.
    Right,
}

/// `scipy.stats.trim1(a, proportiontocut, tail)`: `a` without a proportion of one end (returned in ascending order; SciPy's order is
/// unspecified).
#[must_use]
pub fn trim1(a: &[f64], proportiontocut: f64, tail: Tail) -> Vec<f64> {
    if proportiontocut >= 1.0 {
        return Vec::new();
    }
    let nobs = a.len();
    let cut = (proportiontocut * nobs as f64) as usize;
    let mut v = a.to_vec();
    v.sort_by(f64::total_cmp);
    match tail {
        Tail::Right => v[..nobs - cut].to_vec(),
        Tail::Left => v[cut..].to_vec(),
    }
}

/// `scipy.stats.poisson_means_test(k1, n1, k2, n2, diff, alternative)`: the conditional-free E-test of two Poisson rates.
///
/// # Errors
/// `ValueError` for a negative count, a non-positive sample size, or a negative `diff`.
pub fn poisson_means_test(
    k1: u64,
    n1: f64,
    k2: u64,
    n2: f64,
    diff: f64,
    alternative: Alternative,
) -> Result<TestResult> {
    if n1 <= 0.0 || n2 <= 0.0 {
        return Err(value_error("`n1` and `n2` must be positive."));
    }
    if diff < 0.0 {
        return Err(value_error("`diff` must be greater than or equal to zero."));
    }
    let (k1, k2) = (k1 as f64, k2 as f64);
    let lmbd_hat2 = (k1 + k2) / (n1 + n2) - diff * n1 / (n1 + n2);
    if lmbd_hat2 <= 0.0 {
        return Ok(TestResult {
            statistic: 0.0,
            pvalue: 1.0,
        });
    }
    let var = k1 / (n1 * n1) + k2 / (n2 * n2);
    let t_k1k2 = (k1 / n1 - k2 / n2 - diff) / var.sqrt();
    let (mu1, mu2) = (n1 * (lmbd_hat2 + diff), n2 * lmbd_hat2);
    let d1 = FrozenDiscrete::new(super::discrete::Poisson { mu: mu1 }, 0.0);
    let d2 = FrozenDiscrete::new(super::discrete::Poisson { mu: mu2 }, 0.0);
    let (x1_lb, x1_ub) = (d1.ppf(1e-10), d1.ppf(1.0 - 1e-16));
    let (x2_lb, x2_ub) = (d2.ppf(1e-10), d2.ppf(1.0 - 1e-16));
    let mut pvalue = 0.0;
    let mut x2 = x2_lb;
    while x2 <= x2_ub {
        let px2 = d2.pmf(x2);
        let l2 = x2 / n2;
        let mut x1 = x1_lb;
        while x1 <= x1_ub {
            let l1 = x1 / n1;
            let t = (l1 - l2 - diff) / (l1 / n1 + l2 / n2).sqrt();
            let hit = match alternative {
                Alternative::TwoSided => t.abs() >= t_k1k2.abs(),
                Alternative::Less => t <= t_k1k2,
                Alternative::Greater => t >= t_k1k2,
            };
            if hit {
                pvalue += d1.pmf(x1) * px2;
            }
            x1 += 1.0;
        }
        x2 += 1.0;
    }
    Ok(TestResult {
        statistic: t_k1k2,
        pvalue,
    })
}

/// A sample for [`logrank`]: the times of observed events and the times at which subjects were right-censored.
#[derive(Clone, Copy, Debug)]
pub struct Survival<'a> {
    /// Times of observed events.
    pub uncensored: &'a [f64],
    /// Times of right-censoring.
    pub right: &'a [f64],
}

/// `scipy.stats.logrank(x, y, alternative)`: the log-rank test of two (right-censored) survival samples.
///
/// # Errors
/// `ValueError` for an empty sample or when the variance vanishes.
pub fn logrank(x: Survival<'_>, y: Survival<'_>, alternative: Alternative) -> Result<TestResult> {
    if x.uncensored.len() + x.right.len() == 0 || y.uncensored.len() + y.right.len() == 0 {
        return Err(value_error("`x` and `y` must not be empty."));
    }
    let mut times: Vec<f64> = x.uncensored.iter().chain(y.uncensored).copied().collect();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let count_ge = |v: &[f64], t: f64| v.iter().filter(|&&s| s >= t).count() as f64;
    let count_eq = |v: &[f64], t: f64| v.iter().filter(|&&s| s == t).count() as f64;
    let (mut sum_var, mut sum_exp) = (0.0, 0.0);
    for &t in &times {
        let deaths = count_eq(x.uncensored, t) + count_eq(y.uncensored, t);
        let at_x = count_ge(x.uncensored, t) + count_ge(x.right, t);
        let at_y = count_ge(y.uncensored, t) + count_ge(y.right, t);
        let at = at_x + at_y;
        if at > 1.0 {
            sum_var += at_x * at_y * deaths * (at - deaths) / (at * at * (at - 1.0));
        }
        sum_exp += at_x * (deaths / at);
    }
    let statistic = (x.uncensored.len() as f64 - sum_exp) / sum_var.sqrt();
    let norm = Frozen::new(Norm, 0.0, 1.0);
    let pvalue = match alternative {
        Alternative::Greater => norm.sf(statistic),
        Alternative::Less => norm.cdf(statistic),
        Alternative::TwoSided => 2.0 * norm.sf(statistic.abs()),
    };
    Ok(TestResult {
        statistic,
        pvalue: pvalue.min(1.0),
    })
}

/// The variant of the k-sample Anderson-Darling statistic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KSampVariant {
    /// Scholz and Stephens' mid-rank version (handles ties).
    Midrank,
    /// The right-continuous version.
    Right,
    /// The version for continuous data (no ties).
    Continuous,
}

/// The result of [`anderson_ksamp`].
#[derive(Clone, Debug, PartialEq)]
pub struct AndersonKSamp {
    /// The normalised statistic.
    pub statistic: f64,
    /// The critical values at significance levels 25, 10, 5, 2.5, 1, 0.5 and 0.1 percent.
    pub critical_values: Vec<f64>,
    /// The p-value, interpolated (and capped to `[0.001, 0.25]`).
    pub pvalue: f64,
}

/// The number of elements of the sorted `s` that are `<= v` (`right`) or `< v`.
fn count_le(s: &[f64], v: f64) -> usize {
    s.partition_point(|&x| x <= v)
}

fn count_lt(s: &[f64], v: f64) -> usize {
    s.partition_point(|&x| x < v)
}

/// `scipy.stats.anderson_ksamp(samples, variant=...)` with the interpolated p-value.
///
/// # Errors
/// `ValueError` for fewer than two samples, an empty sample, or fewer than two distinct observations.
pub fn anderson_ksamp(samples: &[&[f64]], variant: KSampVariant) -> Result<AndersonKSamp> {
    let k = samples.len();
    if k < 2 {
        return Err(value_error("anderson_ksamp needs at least two samples"));
    }
    if samples.iter().any(|s| s.is_empty()) {
        return Err(value_error(
            "anderson_ksamp encountered sample without observations",
        ));
    }
    let mut z: Vec<f64> = samples.iter().flat_map(|s| s.iter().copied()).collect();
    z.sort_by(f64::total_cmp);
    let big_n = z.len();
    let mut zstar = z.clone();
    zstar.dedup();
    if zstar.len() < 2 {
        return Err(value_error(
            "anderson_ksamp needs more than one distinct observation",
        ));
    }
    let sorted: Vec<Vec<f64>> = samples
        .iter()
        .map(|s| {
            let mut v = s.to_vec();
            v.sort_by(f64::total_cmp);
            v
        })
        .collect();
    let n: Vec<f64> = sorted.iter().map(|s| s.len() as f64).collect();
    let nf = big_n as f64;
    let kf = k as f64;
    let mut a2kn = 0.0;
    match variant {
        KSampVariant::Midrank => {
            for (i, s) in sorted.iter().enumerate() {
                let mut inner = 0.0;
                for &zj in &zstar {
                    let left = count_lt(&z, zj) as f64;
                    let lj = if big_n == zstar.len() {
                        1.0
                    } else {
                        count_le(&z, zj) as f64 - left
                    };
                    let bj = left + lj / 2.0;
                    let right = count_le(s, zj) as f64;
                    let fij = right - count_lt(s, zj) as f64;
                    let mij = right - fij / 2.0;
                    inner +=
                        lj / nf * (nf * mij - bj * n[i]).powi(2) / (bj * (nf - bj) - nf * lj / 4.0);
                }
                a2kn += inner / n[i];
            }
            a2kn *= (nf - 1.0) / nf;
        }
        KSampVariant::Right => {
            for (i, s) in sorted.iter().enumerate() {
                let mut inner = 0.0;
                let mut bj = 0.0;
                for &zj in &zstar[..zstar.len() - 1] {
                    let lj = (count_le(&z, zj) - count_lt(&z, zj)) as f64;
                    bj += lj;
                    let mij = count_le(s, zj) as f64;
                    inner += lj / nf * (nf * mij - bj * n[i]).powi(2) / (bj * (nf - bj));
                }
                a2kn += inner / n[i];
            }
        }
        KSampVariant::Continuous => {
            for (i, s) in sorted.iter().enumerate() {
                let mut inner = 0.0;
                for (jm, &zj) in z[..big_n - 1].iter().enumerate() {
                    let j = (jm + 1) as f64;
                    let mij = count_le(s, zj) as f64;
                    inner += (nf * mij - j * n[i]).powi(2) / (j * (nf - j));
                }
                a2kn += inner / n[i];
            }
            a2kn /= nf;
        }
    }
    let h_big: f64 = n.iter().map(|v| 1.0 / v).sum();
    let mut hs_cs = Vec::new();
    let mut acc = 0.0;
    for d in (2..big_n).rev() {
        acc += 1.0 / d as f64;
        hs_cs.push(acc);
    }
    let h = hs_cs.last().copied().unwrap_or(0.0) + 1.0;
    let g: f64 = hs_cs
        .iter()
        .enumerate()
        .map(|(i, v)| v / (i + 2) as f64)
        .sum();
    let a = (4.0 * g - 6.0) * (kf - 1.0) + (10.0 - 6.0 * g) * h_big;
    let b = (2.0 * g - 4.0) * kf * kf + 8.0 * h * kf + (2.0 * g - 14.0 * h - 4.0) * h_big - 8.0 * h
        + 4.0 * g
        - 6.0;
    let c = (6.0 * h + 2.0 * g - 2.0) * kf * kf
        + (4.0 * h - 4.0 * g + 6.0) * kf
        + (2.0 * h - 6.0) * h_big
        + 4.0 * h;
    let d = (2.0 * h + 6.0) * kf * kf - 4.0 * h * kf;
    let sigmasq =
        (a * nf.powi(3) + b * nf * nf + c * nf + d) / ((nf - 1.0) * (nf - 2.0) * (nf - 3.0));
    let m = kf - 1.0;
    let a2 = (a2kn - m) / sigmasq.sqrt();
    let b0 = [0.675, 1.281, 1.645, 1.96, 2.326, 2.573, 3.085];
    let b1 = [-0.245, 0.25, 0.678, 1.149, 1.822, 2.364, 3.615];
    let b2 = [-0.105, -0.305, -0.362, -0.391, -0.396, -0.345, -0.154];
    let critical: Vec<f64> = (0..7)
        .map(|i| b0[i] + b1[i] / m.sqrt() + b2[i] / m)
        .collect();
    let sig = [0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001];
    let cmin = critical.iter().copied().fold(f64::INFINITY, f64::min);
    let cmax = critical.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let p = if a2 < cmin {
        0.25
    } else if a2 > cmax {
        0.001
    } else {
        let ys: Vec<f64> = sig.iter().map(|s: &f64| s.ln()).collect();
        let coef = polyfit2(&critical, &ys);
        (coef[0] * a2 * a2 + coef[1] * a2 + coef[2]).exp()
    };
    Ok(AndersonKSamp {
        statistic: a2,
        critical_values: critical,
        pvalue: p,
    })
}

/// The least-squares quadratic `[c2, c1, c0]` through `(x, y)` (`numpy.polyfit(x, y, 2)`), by QR on the centred, scaled abscissa.
fn polyfit2(x: &[f64], y: &[f64]) -> [f64; 3] {
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n as f64;
    let scale = x.iter().map(|v| (v - mean).abs()).fold(0.0_f64, f64::max);
    let t: Vec<f64> = x.iter().map(|v| (v - mean) / scale).collect();
    // modified Gram-Schmidt on the columns 1, t, t^2
    let cols: Vec<Vec<f64>> = vec![vec![1.0; n], t.clone(), t.iter().map(|v| v * v).collect()];
    let mut q: Vec<Vec<f64>> = Vec::new();
    let mut r = [[0.0_f64; 3]; 3];
    for (j, col) in cols.iter().enumerate() {
        let mut v = col.clone();
        for (i, qi) in q.iter().enumerate() {
            let d: f64 = qi.iter().zip(&v).map(|(a, b)| a * b).sum();
            r[i][j] = d;
            for (vk, qk) in v.iter_mut().zip(qi) {
                *vk -= d * qk;
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        r[j][j] = norm;
        q.push(v.iter().map(|a| a / norm).collect());
    }
    let qty: Vec<f64> = q
        .iter()
        .map(|qi| qi.iter().zip(y).map(|(a, b)| a * b).sum())
        .collect();
    let mut beta = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut s = qty[i];
        for j in i + 1..3 {
            s -= r[i][j] * beta[j];
        }
        beta[i] = s / r[i][i];
    }
    // y = b0 + b1 t + b2 t^2 with t = (x - mean) / scale  ->  expand in x
    let (b0, b1, b2) = (beta[0], beta[1] / scale, beta[2] / (scale * scale));
    [b2, b1 - 2.0 * b2 * mean, b0 - b1 * mean + b2 * mean * mean]
}

/// Somers' D of a contingency table (`scipy.stats.somersd(table)`; rows are the independent variable).
///
/// # Errors
/// `ValueError` for a ragged table.
pub fn somersd_table(table: &[Vec<f64>], alternative: Alternative) -> Result<TestResult> {
    let rows = table.len();
    let cols = table.first().map_or(0, Vec::len);
    if table.iter().any(|r| r.len() != cols) {
        return Err(value_error("The contingency table must be rectangular."));
    }
    if rows <= 1 || cols <= 1 {
        return Ok(TestResult {
            statistic: f64::NAN,
            pvalue: f64::NAN,
        });
    }
    let block = |r0: usize, r1: usize, c0: usize, c1: usize| -> f64 {
        table[r0..r1]
            .iter()
            .map(|r| r[c0..c1].iter().sum::<f64>())
            .sum()
    };
    let (mut pa, mut qa, mut s_ad, mut na) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..rows {
        for j in 0..cols {
            let a = table[i][j];
            na += a;
            let conc = block(0, i, 0, j) + block(i + 1, rows, j + 1, cols);
            let disc = block(0, i, j + 1, cols) + block(i + 1, rows, 0, j);
            pa += a * conc;
            qa += a * disc;
            s_ad += a * (conc - disc).powi(2);
        }
    }
    let sri2: f64 = table.iter().map(|r| r.iter().sum::<f64>().powi(2)).sum();
    let d = (pa - qa) / (na * na - sri2);
    let s = s_ad - (pa - qa).powi(2) / na;
    let z = (pa - qa) / (4.0 * s).sqrt();
    let norm = Frozen::new(Norm, 0.0, 1.0);
    let p = match alternative {
        Alternative::Greater => norm.sf(z),
        Alternative::Less => norm.cdf(z),
        Alternative::TwoSided => 2.0 * norm.sf(z.abs()),
    };
    Ok(TestResult {
        statistic: d,
        pvalue: p.min(1.0),
    })
}

/// `scipy.stats.somersd(x, y, alternative)`: Somers' D of `y` given `x` from two rankings (via their cross-tabulation).
///
/// # Errors
/// `ValueError` for rankings of unequal length.
pub fn somersd(x: &[f64], y: &[f64], alternative: Alternative) -> Result<TestResult> {
    if x.len() != y.len() {
        return Err(value_error("Rankings must be of equal length."));
    }
    let uniq = |v: &[f64]| {
        let mut u = v.to_vec();
        u.sort_by(f64::total_cmp);
        u.dedup();
        u
    };
    let (ux, uy) = (uniq(x), uniq(y));
    let mut table = vec![vec![0.0; uy.len()]; ux.len()];
    for (a, b) in x.iter().zip(y) {
        let i = ux.partition_point(|v| v < a);
        let j = uy.partition_point(|v| v < b);
        table[i][j] += 1.0;
    }
    somersd_table(&table, alternative)
}

/// How [`page_trend_test`] computes the p-value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageMethod {
    /// Exact for small tables, normal approximation otherwise (`'auto'`).
    Auto,
    /// The exact distribution of Page's L.
    Exact,
    /// The normal approximation.
    Asymptotic,
}

/// The result of [`page_trend_test`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageTrend {
    /// Page's L statistic.
    pub statistic: f64,
    /// The one-sided p-value.
    pub pvalue: f64,
    /// The method used.
    pub method: PageMethod,
}

/// Exact survival function `P(L >= l)` for `m` rows of `n` ranks.
fn page_exact_sf(l: i64, m: usize, n: usize) -> f64 {
    // distribution of L for one row: all permutations of 1..=n against 1..=n
    let a = (n * (n + 1) * (n + 2) / 6) as i64;
    let b = (n * (n + 1) * (2 * n + 1) / 6) as i64;
    let width = (b - a + 1) as usize;
    let mut single = vec![0.0; width];
    let mut perm: Vec<usize> = (1..=n).collect();
    // Heap's algorithm over permutations
    let mut count = 0.0;
    let mut c = vec![0usize; n];
    let mut record = |p: &[usize]| {
        let s: usize = p.iter().enumerate().map(|(i, &v)| (i + 1) * v).sum();
        single[s - a as usize] += 1.0;
        count += 1.0;
    };
    record(&perm);
    let mut i = 0;
    while i < n {
        if c[i] < i {
            if i % 2 == 0 {
                perm.swap(0, i);
            } else {
                perm.swap(c[i], i);
            }
            record(&perm);
            c[i] += 1;
            i = 0;
        } else {
            c[i] = 0;
            i += 1;
        }
    }
    for v in &mut single {
        *v /= count;
    }
    // convolve m times
    let mut dist = single.clone();
    for _ in 1..m {
        let mut next = vec![0.0; dist.len() + width - 1];
        for (i, &p) in dist.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            for (j, &q) in single.iter().enumerate() {
                next[i + j] += p * q;
            }
        }
        dist = next;
    }
    let lo = m as i64 * a;
    let start = (l - lo).max(0) as usize;
    dist.iter().skip(start).sum()
}

/// `scipy.stats.page_trend_test(data, predicted_ranks, ranked, method)`: Page's L test for ordered alternatives. `data`
/// has one row per observation and one column per condition; `predicted_ranks` defaults to `1..=n`.
///
/// # Errors
/// `ValueError` for ragged or too-small data, wrong-sized `predicted_ranks`, invalid ranks with `ranked`, or repeated
/// predicted ranks.
pub fn page_trend_test(
    data: &[&[f64]],
    predicted_ranks: Option<&[f64]>,
    ranked: bool,
    method: PageMethod,
) -> Result<PageTrend> {
    let m = data.len();
    if m == 0 {
        return Err(value_error("`data` must be a 2D array"));
    }
    let n = data[0].len();
    if n < 3 {
        return Err(value_error("`data` must have at least three columns"));
    }
    if data.iter().any(|r| r.len() != n) {
        return Err(value_error("`data` rows must have equal length"));
    }
    let predicted: Vec<f64> = match predicted_ranks {
        Some(p) => {
            if p.len() != n {
                return Err(value_error(
                    "`predicted_ranks` must have one entry per column",
                ));
            }
            let mut s = p.to_vec();
            s.sort_by(f64::total_cmp);
            if s.iter()
                .enumerate()
                .any(|(i, &v)| (v - (i + 1) as f64).abs() > 0.0)
            {
                return Err(value_error(
                    "`predicted_ranks` must be a permutation of 1..=n",
                ));
            }
            p.to_vec()
        }
        None => (1..=n).map(|v| v as f64).collect(),
    };
    let ranks: Vec<Vec<f64>> = if ranked {
        for r in data {
            let mut s = r.to_vec();
            s.sort_by(f64::total_cmp);
            if s.iter().enumerate().any(|(i, &v)| v != (i + 1) as f64) {
                return Err(value_error("`data` is not properly ranked"));
            }
        }
        data.iter().map(|r| r.to_vec()).collect()
    } else {
        data.iter()
            .map(|r| rankdata(r, RankMethod::Average))
            .collect()
    };
    let l: f64 = (0..n)
        .map(|j| predicted[j] * ranks.iter().map(|r| r[j]).sum::<f64>())
        .sum();
    let used = match method {
        PageMethod::Auto => {
            if n > 8 || (m > 12 && n > 3) || m > 20 {
                PageMethod::Asymptotic
            } else {
                PageMethod::Exact
            }
        }
        other => other,
    };
    let (mf, nf) = (m as f64, n as f64);
    let pvalue = if used == PageMethod::Asymptotic {
        let e0 = mf * nf * (nf + 1.0).powi(2) / 4.0;
        let v0 = mf * nf * nf * (nf + 1.0) * (nf * nf - 1.0) / 144.0;
        1.0 - sp::ndtr((l - e0) / v0.sqrt())
    } else {
        page_exact_sf(l as i64, m, n)
    };
    let pvalue = if used == PageMethod::Asymptotic {
        // survival function without cancellation
        let e0 = mf * nf * (nf + 1.0).powi(2) / 4.0;
        let v0 = mf * nf * nf * (nf + 1.0) * (nf * nf - 1.0) / 144.0;
        sp::ndtr(-(l - e0) / v0.sqrt())
    } else {
        pvalue
    };
    Ok(PageTrend {
        statistic: l,
        pvalue,
        method: used,
    })
}

/// `scipy.stats.wasserstein_distance_nd(u_values, v_values, u_weights, v_weights)`: the first Wasserstein distance between two
/// weighted point clouds under the Euclidean metric, solved as the transport linear program.
///
/// # Errors
/// `ValueError` for empty or ragged input, mismatched dimensions or weights, or negative weights.
pub fn wasserstein_distance_nd(
    u: &[Vec<f64>],
    v: &[Vec<f64>],
    u_weights: Option<&[f64]>,
    v_weights: Option<&[f64]>,
) -> Result<f64> {
    use crate::optimize::{LinearProgram, linprog};
    use crate::spatial::{Metric, cdist};
    let (m, n) = (u.len(), v.len());
    if m == 0 || n == 0 {
        return Err(value_error("distribution must contain at least one value"));
    }
    if u[0].len() != v[0].len() {
        return Err(value_error(
            "`u_values` and `v_values` must have the same number of columns",
        ));
    }
    if u.iter().flatten().any(|x| x.is_infinite()) || v.iter().flatten().any(|x| x.is_infinite()) {
        let (a, b) = (
            u.iter().flatten().any(|x| x.is_infinite()),
            v.iter().flatten().any(|x| x.is_infinite()),
        );
        return Ok(if a ^ b { f64::INFINITY } else { f64::NAN });
    }
    let norm = |w: Option<&[f64]>, len: usize| -> Result<Vec<f64>> {
        match w {
            None => Ok(vec![1.0 / len as f64; len]),
            Some(w) => {
                if w.len() != len || w.iter().any(|&x| x < 0.0 || x.is_nan()) {
                    return Err(value_error("invalid weights"));
                }
                let s: f64 = w.iter().sum();
                if s <= 0.0 {
                    return Err(value_error("weights must have a positive sum"));
                }
                Ok(w.iter().map(|x| x / s).collect())
            }
        }
    };
    let pu = norm(u_weights, m)?;
    let pv = norm(v_weights, n)?;
    let d = cdist(u, v, &Metric::Euclidean)?;
    let c: Vec<f64> = d.iter().flatten().copied().collect();
    // one equality is redundant (both marginals sum to one), so the last column constraint is dropped
    let mut a_eq = Vec::with_capacity(m + n - 1);
    let mut b_eq = Vec::with_capacity(m + n - 1);
    for i in 0..m {
        let mut row = vec![0.0; m * n];
        for j in 0..n {
            row[i * n + j] = 1.0;
        }
        a_eq.push(row);
        b_eq.push(pu[i]);
    }
    for j in 0..n - 1 {
        let mut row = vec![0.0; m * n];
        for i in 0..m {
            row[i * n + j] = 1.0;
        }
        a_eq.push(row);
        b_eq.push(pv[j]);
    }
    let lp = LinearProgram {
        c,
        a_ub: Vec::new(),
        b_ub: Vec::new(),
        a_eq,
        b_eq,
        bounds: None,
    };
    let res = linprog(&lp)?;
    if !res.success {
        return Err(value_error("transport problem could not be solved"));
    }
    Ok(res.fun)
}

/// How [`weightedtau`] ranks the observations that set the weights.
#[derive(Clone, Debug, PartialEq)]
pub enum WeightRank {
    /// `rank=True`: by decreasing lexicographic order of `(x, y)`, and of `(y, x)`, averaging the two results.
    Auto,
    /// `rank=False`: by position in the input.
    Position,
    /// An explicit array of ranks.
    Given(Vec<usize>),
}

/// `scipy.stats.weightedtau(x, y, rank=, weigher=, additive=)`: Vigna's weighted Kendall tau (hyperbolic weights `1 / (rank + 1)`
/// by default). The p-value is `NaN`, as in SciPy.
///
/// # Errors
/// `ValueError` for inputs of different lengths or fewer than two values, or a rank array of the wrong length.
pub fn weightedtau(
    x: &[f64],
    y: &[f64],
    rank: &WeightRank,
    weigher: Option<&dyn Fn(f64) -> f64>,
    additive: bool,
) -> Result<TestResult> {
    let n = x.len();
    if n != y.len() {
        return Err(value_error(
            "All inputs to `weightedtau` must be of the same size",
        ));
    }
    if n < 2 {
        return Err(value_error("`weightedtau` needs at least two observations"));
    }
    let default = |r: f64| 1.0 / (r + 1.0);
    let w = |r: usize| weigher.map_or_else(|| default(r as f64), |f| f(r as f64));
    let tau = |ranks: &[usize]| -> f64 {
        let (mut num, mut dx, mut dy) = (0.0, 0.0, 0.0);
        for i in 0..n {
            for j in i + 1..n {
                let wij = if additive {
                    w(ranks[i]) + w(ranks[j])
                } else {
                    w(ranks[i]) * w(ranks[j])
                };
                let sx = (x[i] - x[j])
                    .partial_cmp(&0.0)
                    .map_or(0.0, |o| o as i8 as f64);
                let sy = (y[i] - y[j])
                    .partial_cmp(&0.0)
                    .map_or(0.0, |o| o as i8 as f64);
                num += wij * sx * sy;
                dx += wij * sx.abs();
                dy += wij * sy.abs();
            }
        }
        num / (dx * dy).sqrt()
    };
    let lex_ranks = |a: &[f64], b: &[f64]| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&i, &j| {
            a[j].partial_cmp(&a[i])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b[j].partial_cmp(&b[i]).unwrap_or(std::cmp::Ordering::Equal))
                .then(j.cmp(&i))
        });
        let mut r = vec![0usize; n];
        for (pos, &i) in idx.iter().enumerate() {
            r[i] = pos;
        }
        r
    };
    let statistic = match rank {
        WeightRank::Auto => 0.5 * (tau(&lex_ranks(x, y)) + tau(&lex_ranks(y, x))),
        WeightRank::Position => tau(&(0..n).collect::<Vec<_>>()),
        WeightRank::Given(r) => {
            if r.len() != n {
                return Err(value_error(
                    "The rank array must have the length of the data",
                ));
            }
            tau(r)
        }
    };
    Ok(TestResult {
        statistic,
        pvalue: f64::NAN,
    })
}

/// The result of [`barnard_exact`] and [`boschloo_exact`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactTableResult {
    /// The Wald statistic (Barnard) or Fisher's p-value (Boschloo) of the observed table.
    pub statistic: f64,
    /// The p-value, maximised over the nuisance parameter.
    pub pvalue: f64,
}

/// The largest value of `f` on `[0, 1]`: a 2001-point grid, then golden-section refinement around
/// every local maximum of the grid.
///
/// SciPy hands the same problem to `shgo` with a Sobol sample, which refines to a local maximum from
/// each sample point; the global maximum is what both reach for these smooth log-polynomials.
fn maximize_unit(f: &dyn Fn(f64) -> f64) -> f64 {
    const N: usize = 2000;
    let grid: Vec<f64> = (0..=N).map(|i| f(i as f64 / N as f64)).collect();
    let mut best = grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for i in 0..=N {
        let left = if i == 0 {
            f64::NEG_INFINITY
        } else {
            grid[i - 1]
        };
        let right = if i == N {
            f64::NEG_INFINITY
        } else {
            grid[i + 1]
        };
        if !(grid[i] >= left && grid[i] >= right) || !grid[i].is_finite() {
            continue;
        }
        let (mut a, mut b) = (
            (i.saturating_sub(1)) as f64 / N as f64,
            ((i + 1).min(N)) as f64 / N as f64,
        );
        let g = (5.0_f64.sqrt() - 1.0) / 2.0;
        let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
        let (mut fc, mut fd) = (f(c), f(d));
        for _ in 0..80 {
            if fc > fd {
                b = d;
                d = c;
                fd = fc;
                c = b - g * (b - a);
                fc = f(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + g * (b - a);
                fd = f(d);
            }
        }
        best = best.max(fc).max(fd);
    }
    best
}

/// The maximum over the nuisance parameter `pi` of the probability of the cells in `mask` under two
/// independent binomials with a common success probability.
fn max_nuisance_pvalue(c1: usize, c2: usize, mask: &[Vec<bool>]) -> f64 {
    let n = (c1 + c2) as f64;
    let log_comb = |m: usize| -> Vec<f64> {
        (0..=m)
            .map(|k| {
                sp::gammaln(m as f64 + 1.0)
                    - sp::gammaln(k as f64 + 1.0)
                    - sp::gammaln((m - k) as f64 + 1.0)
            })
            .collect()
    };
    let (l1, l2) = (log_comb(c1), log_comb(c2));
    let cells: Vec<(f64, f64)> = (0..=c1)
        .flat_map(|x1| (0..=c2).map(move |x2| (x1, x2)))
        .filter(|&(x1, x2)| mask[x1][x2])
        .map(|(x1, x2)| (l1[x1] + l2[x2], (x1 + x2) as f64))
        .collect();
    let logp = |pi: f64| -> f64 {
        let (lp, lq) = (pi.ln(), (1.0 - pi).ln());
        let terms: Vec<f64> = cells
            .iter()
            .map(|&(lc, s)| {
                lc + if s == 0.0 { 0.0 } else { s * lp } + if s == n { 0.0 } else { (n - s) * lq }
            })
            .collect();
        let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = terms.iter().map(|t| (t - top).exp()).sum();
        if sum > 0.0 {
            top + sum.ln()
        } else {
            f64::NEG_INFINITY
        }
    };
    maximize_unit(&logp).exp().clamp(0.0, 1.0)
}

fn check_exact_table(table: [[i64; 2]; 2]) -> Result<()> {
    if table.iter().flatten().any(|&v| v < 0) {
        return Err(value_error("All values in `table` must be nonnegative."));
    }
    Ok(())
}

/// `scipy.stats.barnard_exact(table, alternative, pooled)`.
///
/// SciPy maximises the nuisance-parameter p-value with `shgo` on 32 Sobol points; here the maximum is
/// located on a fine grid and refined, so the two agree to the accuracy `shgo` reaches (about 1e-6).
///
/// # Errors
/// `ValueError` for negative counts.
pub fn barnard_exact(
    table: [[i64; 2]; 2],
    alternative: Alternative,
    pooled: bool,
) -> Result<ExactTableResult> {
    check_exact_table(table)?;
    let (col1, col2) = (table[0][0] + table[1][0], table[0][1] + table[1][1]);
    if col1 == 0 || col2 == 0 {
        return Ok(ExactTableResult {
            statistic: f64::NAN,
            pvalue: 1.0,
        });
    }
    let (c1, c2) = (col1 as usize, col2 as usize);
    let wald = |x1: usize, x2: usize| -> f64 {
        let (p1, p2) = (x1 as f64 / c1 as f64, x2 as f64 / c2 as f64);
        let variance = if pooled {
            let p = (x1 + x2) as f64 / (c1 + c2) as f64;
            p * (1.0 - p) * (1.0 / c1 as f64 + 1.0 / c2 as f64)
        } else {
            p1 * (1.0 - p1) / c1 as f64 + p2 * (1.0 - p2) / c2 as f64
        };
        if p1 == p2 {
            0.0
        } else {
            (p1 - p2) / variance.sqrt()
        }
    };
    let observed = wald(table[0][0] as usize, table[0][1] as usize);
    let mask: Vec<Vec<bool>> = (0..=c1)
        .map(|x1| {
            (0..=c2)
                .map(|x2| {
                    let w = wald(x1, x2);
                    match alternative {
                        Alternative::TwoSided => w.abs() >= observed.abs(),
                        Alternative::Less => w <= observed,
                        Alternative::Greater => w >= observed,
                    }
                })
                .collect()
        })
        .collect();
    Ok(ExactTableResult {
        statistic: observed,
        pvalue: max_nuisance_pvalue(c1, c2, &mask),
    })
}

/// `scipy.stats.boschloo_exact(table, alternative)`; see [`barnard_exact`] for how the maximisation
/// differs from SciPy's `shgo`.
///
/// # Errors
/// `ValueError` for negative counts.
pub fn boschloo_exact(table: [[i64; 2]; 2], alternative: Alternative) -> Result<ExactTableResult> {
    check_exact_table(table)?;
    let (col1, col2) = (table[0][0] + table[1][0], table[0][1] + table[1][1]);
    if col1 == 0 || col2 == 0 {
        return Ok(ExactTableResult {
            statistic: f64::NAN,
            pvalue: f64::NAN,
        });
    }
    if alternative == Alternative::TwoSided {
        let less = boschloo_exact(table, Alternative::Less)?;
        let greater = boschloo_exact(table, Alternative::Greater)?;
        let res = if less.pvalue < greater.pvalue {
            less
        } else {
            greater
        };
        return Ok(ExactTableResult {
            statistic: res.statistic,
            pvalue: (2.0 * res.pvalue).clamp(0.0, 1.0),
        });
    }
    let (c1, c2) = (col1 as usize, col2 as usize);
    let total = (c1 + c2) as f64;
    let pv = |x1: usize, x2: usize| -> f64 {
        let s = (x1 + x2) as f64;
        if alternative == Alternative::Less {
            FrozenDiscrete::new(
                super::discrete::Hypergeom {
                    m: total,
                    n: s,
                    big_n: c1 as f64,
                },
                0.0,
            )
            .cdf(x1 as f64)
        } else {
            FrozenDiscrete::new(
                super::discrete::Hypergeom {
                    m: total,
                    n: s,
                    big_n: c2 as f64,
                },
                0.0,
            )
            .cdf(x2 as f64)
        }
    };
    let observed = pv(table[0][0] as usize, table[0][1] as usize);
    let mask: Vec<Vec<bool>> = (0..=c1)
        .map(|x1| {
            (0..=c2)
                .map(|x2| pv(x1, x2) <= observed * (1.0 + 1e-13))
                .collect()
        })
        .collect();
    Ok(ExactTableResult {
        statistic: observed,
        pvalue: max_nuisance_pvalue(c1, c2, &mask),
    })
}
