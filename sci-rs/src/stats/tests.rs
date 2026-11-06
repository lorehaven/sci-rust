//! Statistical tests: t-tests, chi-squared tests, correlation, regression, rank tests, variance tests, normality tests.

use super::describe::{RankMethod, kurtosis, mean, median, rankdata, skew, tiecorrect, var};
use super::discrete::{Binom, DiscreteDist, FrozenDiscrete, Hypergeom};
use super::dist::{Beta, Chi2, FDist, Frozen, Norm, StudentT};
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The alternative hypothesis of a test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Alternative {
    /// The statistics differ (the default).
    #[default]
    TwoSided,
    /// The first is less.
    Less,
    /// The first is greater.
    Greater,
}

/// A test statistic and its p-value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TestResult {
    /// The statistic.
    pub statistic: f64,
    /// The p-value.
    pub pvalue: f64,
}

/// A t statistic, its p-value and degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TTest {
    /// The statistic.
    pub statistic: f64,
    /// The p-value.
    pub pvalue: f64,
    /// The degrees of freedom.
    pub df: f64,
}

fn t_pvalue(t: f64, df: f64, alternative: Alternative) -> f64 {
    let d = Frozen::new(StudentT { df }, 0.0, 1.0);
    match alternative {
        Alternative::TwoSided => 2.0 * d.sf(t.abs()),
        Alternative::Less => d.cdf(t),
        Alternative::Greater => d.sf(t),
    }
}

/// `scipy.stats.ttest_1samp(a, popmean, alternative)`.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn ttest_1samp(a: &[f64], popmean: f64, alternative: Alternative) -> Result<TTest> {
    if a.is_empty() {
        return Err(value_error("The input must not be empty."));
    }
    let n = a.len() as f64;
    let d = mean(a) - popmean;
    let v = var(a, 1);
    let denom = (v / n).sqrt();
    let t = d / denom;
    let df = n - 1.0;
    Ok(TTest {
        statistic: t,
        pvalue: t_pvalue(t, df, alternative),
        df,
    })
}

/// `scipy.stats.ttest_ind(a, b, equal_var, alternative)`.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn ttest_ind(a: &[f64], b: &[f64], equal_var: bool, alternative: Alternative) -> Result<TTest> {
    if a.is_empty() || b.is_empty() {
        return Err(value_error("The input must not be empty."));
    }
    let (n1, n2) = (a.len() as f64, b.len() as f64);
    let (v1, v2) = (var(a, 1), var(b, 1));
    let (m1, m2) = (mean(a), mean(b));
    let (df, denom) = if equal_var {
        let df = n1 + n2 - 2.0;
        let svar = ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) / df;
        (df, (svar * (1.0 / n1 + 1.0 / n2)).sqrt())
    } else {
        let vn1 = v1 / n1;
        let vn2 = v2 / n2;
        let df = (vn1 + vn2).powi(2) / (vn1.powi(2) / (n1 - 1.0) + vn2.powi(2) / (n2 - 1.0));
        (if df.is_nan() { 1.0 } else { df }, (vn1 + vn2).sqrt())
    };
    let t = (m1 - m2) / denom;
    Ok(TTest {
        statistic: t,
        pvalue: t_pvalue(t, df, alternative),
        df,
    })
}

/// `scipy.stats.ttest_rel(a, b, alternative)`: the paired t-test.
///
/// # Errors
/// `ValueError` if the samples differ in length.
pub fn ttest_rel(a: &[f64], b: &[f64], alternative: Alternative) -> Result<TTest> {
    if a.len() != b.len() {
        return Err(value_error("unequal length arrays"));
    }
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    ttest_1samp(&d, 0.0, alternative)
}

/// `scipy.stats.ttest_ind_from_stats`.
#[must_use]
pub fn ttest_ind_from_stats(
    mean1: f64,
    std1: f64,
    nobs1: f64,
    mean2: f64,
    std2: f64,
    nobs2: f64,
    equal_var: bool,
) -> TTest {
    let (v1, v2) = (std1 * std1, std2 * std2);
    let (df, denom) = if equal_var {
        let df = nobs1 + nobs2 - 2.0;
        let svar = ((nobs1 - 1.0) * v1 + (nobs2 - 1.0) * v2) / df;
        (df, (svar * (1.0 / nobs1 + 1.0 / nobs2)).sqrt())
    } else {
        let vn1 = v1 / nobs1;
        let vn2 = v2 / nobs2;
        let df = (vn1 + vn2).powi(2) / (vn1.powi(2) / (nobs1 - 1.0) + vn2.powi(2) / (nobs2 - 1.0));
        (if df.is_nan() { 1.0 } else { df }, (vn1 + vn2).sqrt())
    };
    let t = (mean1 - mean2) / denom;
    TTest {
        statistic: t,
        pvalue: t_pvalue(t, df, Alternative::TwoSided),
        df,
    }
}

/// `scipy.stats.power_divergence(f_obs, f_exp, ddof, lambda_)`; `lambda_` of 1 is Pearson's chi-squared, 0 the G-test.
///
/// # Errors
/// `ValueError` for observed and expected counts of different lengths, or that do not have the same sum.
pub fn power_divergence(
    f_obs: &[f64],
    f_exp: Option<&[f64]>,
    ddof: usize,
    lambda_: f64,
) -> Result<TestResult> {
    let k = f_obs.len();
    let exp: Vec<f64> = match f_exp {
        Some(e) => {
            if e.len() != k {
                return Err(value_error(
                    "shape mismatch: f_obs and f_exp could not be broadcast together",
                ));
            }
            e.to_vec()
        }
        None => vec![mean(f_obs); k],
    };
    if f_exp.is_some() {
        let (so, se): (f64, f64) = (f_obs.iter().sum(), exp.iter().sum());
        if (so - se).abs() > 1e-8 * so.abs().max(1.0) {
            return Err(value_error(format!(
                "For each axis slice, the sum of the observed frequencies must agree with the sum of the expected frequencies to a relative tolerance of 1e-08, but the percent differences are:\n{}",
                (so - se).abs() / se
            )));
        }
    }
    let terms: Vec<f64> = if lambda_ == 1.0 {
        f_obs
            .iter()
            .zip(&exp)
            .map(|(o, e)| (o - e).powi(2) / e)
            .collect()
    } else if lambda_ == 0.0 {
        f_obs
            .iter()
            .zip(&exp)
            .map(|(o, e)| 2.0 * sp::xlogy(*o, o / e))
            .collect()
    } else if lambda_ == -1.0 {
        f_obs
            .iter()
            .zip(&exp)
            .map(|(o, e)| 2.0 * sp::xlogy(*e, e / o))
            .collect()
    } else {
        f_obs
            .iter()
            .zip(&exp)
            .map(|(o, e)| 2.0 * o * ((o / e).powf(lambda_) - 1.0) / (lambda_ * (lambda_ + 1.0)))
            .collect()
    };
    let stat: f64 = terms.iter().sum();
    let df = k as f64 - 1.0 - ddof as f64;
    Ok(TestResult {
        statistic: stat,
        pvalue: Frozen::new(Chi2 { df }, 0.0, 1.0).sf(stat),
    })
}

/// `scipy.stats.chisquare(f_obs, f_exp, ddof)`.
///
/// # Errors
/// As [`power_divergence`].
pub fn chisquare(f_obs: &[f64], f_exp: Option<&[f64]>, ddof: usize) -> Result<TestResult> {
    power_divergence(f_obs, f_exp, ddof, 1.0)
}

/// The result of [`chi2_contingency`].
#[derive(Clone, Debug, PartialEq)]
pub struct Chi2Contingency {
    /// The test statistic.
    pub statistic: f64,
    /// The p-value.
    pub pvalue: f64,
    /// The degrees of freedom.
    pub dof: usize,
    /// The expected frequencies.
    pub expected_freq: Vec<Vec<f64>>,
}

/// `scipy.stats.chi2_contingency(observed, correction)`.
///
/// # Errors
/// `ValueError` for negative frequencies, a ragged table, or a zero margin.
pub fn chi2_contingency(observed: &[Vec<f64>], correction: bool) -> Result<Chi2Contingency> {
    let r = observed.len();
    let c = observed.first().map_or(0, Vec::len);
    if r == 0 || c == 0 || observed.iter().any(|row| row.len() != c) {
        return Err(value_error(
            "The input must be a non-empty rectangular table.",
        ));
    }
    if observed.iter().flatten().any(|v| *v < 0.0) {
        return Err(value_error("All values in `observed` must be nonnegative."));
    }
    let total: f64 = observed.iter().flatten().sum();
    let row_sums: Vec<f64> = observed.iter().map(|row| row.iter().sum()).collect();
    let col_sums: Vec<f64> = (0..c)
        .map(|j| observed.iter().map(|row| row[j]).sum())
        .collect();
    let expected: Vec<Vec<f64>> = (0..r)
        .map(|i| (0..c).map(|j| row_sums[i] * col_sums[j] / total).collect())
        .collect();
    let dof = (r - 1) * (c - 1);
    if dof == 0 {
        return Ok(Chi2Contingency {
            statistic: 0.0,
            pvalue: 1.0,
            dof,
            expected_freq: expected,
        });
    }
    if expected.iter().flatten().any(|e| *e == 0.0) {
        return Err(value_error(
            "The internally computed table of expected frequencies has a zero element.",
        ));
    }
    let mut obs = observed.to_vec();
    if dof == 1 && correction {
        for i in 0..r {
            for j in 0..c {
                let diff = expected[i][j] - obs[i][j];
                let direction = if diff > 0.0 {
                    1.0
                } else if diff < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                obs[i][j] += direction * diff.abs().min(0.5);
            }
        }
    }
    let flat_o: Vec<f64> = obs.iter().flatten().copied().collect();
    let flat_e: Vec<f64> = expected.iter().flatten().copied().collect();
    let stat: f64 = flat_o
        .iter()
        .zip(&flat_e)
        .map(|(o, e)| (o - e).powi(2) / e)
        .sum();
    let pvalue = Frozen::new(Chi2 { df: dof as f64 }, 0.0, 1.0).sf(stat);
    Ok(Chi2Contingency {
        statistic: stat,
        pvalue,
        dof,
        expected_freq: expected,
    })
}

/// `scipy.stats.fisher_exact(table, alternative)` for a 2 by 2 table: the sample odds ratio and the p-value.
///
/// # Errors
/// `ValueError` for negative counts.
pub fn fisher_exact(table: [[i64; 2]; 2], alternative: Alternative) -> Result<TestResult> {
    if table.iter().flatten().any(|v| *v < 0) {
        return Err(value_error("All values in `table` must be nonnegative."));
    }
    let c = table.map(|r| r.map(|v| v as f64));
    if c[0][0] + c[1][0] == 0.0
        || c[0][1] + c[1][1] == 0.0
        || c[0][0] + c[0][1] == 0.0
        || c[1][0] + c[1][1] == 0.0
    {
        return Ok(TestResult {
            statistic: f64::NAN,
            pvalue: 1.0,
        });
    }
    let oddsratio = if c[1][0] > 0.0 && c[0][1] > 0.0 {
        c[0][0] * c[1][1] / (c[1][0] * c[0][1])
    } else {
        f64::INFINITY
    };
    let n1 = c[0][0] + c[0][1];
    let n2 = c[1][0] + c[1][1];
    let n = c[0][0] + c[1][0];
    let dist = FrozenDiscrete::new(
        Hypergeom {
            m: n1 + n2,
            n: n1,
            big_n: n,
        },
        0.0,
    );
    let pvalue = match alternative {
        Alternative::Less => dist.cdf(c[0][0]),
        Alternative::Greater => FrozenDiscrete::new(
            Hypergeom {
                m: n1 + n2,
                n: n1,
                big_n: c[0][1] + c[1][1],
            },
            0.0,
        )
        .cdf(c[0][1]),
        Alternative::TwoSided => {
            let pexact = dist.pmf(c[0][0]);
            let gamma = 1.0 + 1e-14;
            let (lo, hi) = Hypergeom {
                m: n1 + n2,
                n: n1,
                big_n: n,
            }
            .support();
            let mut p = 0.0;
            let mut k = lo;
            while k <= hi {
                let pk = dist.pmf(k);
                if pk <= pexact * gamma {
                    p += pk;
                }
                k += 1.0;
            }
            p
        }
    };
    Ok(TestResult {
        statistic: oddsratio,
        pvalue: pvalue.min(1.0),
    })
}

/// `scipy.stats.pearsonr(x, y)`: the correlation coefficient and the two-sided p-value.
///
/// # Errors
/// `ValueError` for samples of different lengths or fewer than two points.
pub fn pearsonr(x: &[f64], y: &[f64]) -> Result<TestResult> {
    if x.len() != y.len() {
        return Err(value_error("x and y must have the same length."));
    }
    let n = x.len();
    if n < 2 {
        return Err(value_error("x and y must have length at least 2."));
    }
    let (mx, my) = (mean(x), mean(y));
    let xm: Vec<f64> = x.iter().map(|v| v - mx).collect();
    let ym: Vec<f64> = y.iter().map(|v| v - my).collect();
    let nx = xm.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ny = ym.iter().map(|v| v * v).sum::<f64>().sqrt();
    let r = xm
        .iter()
        .zip(&ym)
        .map(|(a, b)| (a / nx) * (b / ny))
        .sum::<f64>()
        .clamp(-1.0, 1.0);
    if n == 2 {
        return Ok(TestResult {
            statistic: r.signum(),
            pvalue: 1.0,
        });
    }
    let ab = n as f64 / 2.0 - 1.0;
    let dist = Frozen::new(Beta { a: ab, b: ab }, -1.0, 2.0);
    Ok(TestResult {
        statistic: r,
        pvalue: 2.0 * dist.sf(r.abs()),
    })
}

/// `scipy.stats.spearmanr(x, y)`: the rank correlation and the two-sided p-value.
///
/// # Errors
/// `ValueError` for samples of different lengths or fewer than two points.
pub fn spearmanr(x: &[f64], y: &[f64]) -> Result<TestResult> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(value_error(
            "The input must have the same length, at least 2.",
        ));
    }
    let n = x.len();
    let rx = rankdata(x, RankMethod::Average);
    let ry = rankdata(y, RankMethod::Average);
    let (mx, my) = (mean(&rx), mean(&ry));
    let xm: Vec<f64> = rx.iter().map(|v| v - mx).collect();
    let ym: Vec<f64> = ry.iter().map(|v| v - my).collect();
    let nx = xm.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ny = ym.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rs = (xm.iter().zip(&ym).map(|(a, b)| a * b).sum::<f64>() / (nx * ny)).clamp(-1.0, 1.0);
    let dof = n as f64 - 2.0;
    let denom = (rs + 1.0) * (1.0 - rs);
    let t = rs * (dof / denom).sqrt();
    let pvalue = if denom == 0.0 && dof > 0.0 {
        0.0
    } else {
        2.0 * Frozen::new(StudentT { df: dof }, 0.0, 1.0).sf(t.abs())
    };
    Ok(TestResult {
        statistic: rs,
        pvalue,
    })
}

/// The number of permutations of `n` items with at most `k` inversions, divided by `n!`... as the two-sided exact p-value.
fn kendall_exact_p(n: usize, k: usize) -> f64 {
    let tot = n * (n - 1) / 2;
    let k = k.min(tot - k.min(tot));
    if n <= 1 {
        return 1.0;
    }
    // Mahonian numbers: counts of permutations by inversions
    let mut counts = vec![1.0_f64];
    for m in 2..=n {
        let mut next = vec![0.0; counts.len() + m - 1];
        for (i, c) in counts.iter().enumerate() {
            for j in 0..m {
                next[i + j] += c;
            }
        }
        counts = next;
    }
    let fact: f64 = (1..=n).map(|v| v as f64).product();
    let c: f64 = counts[..=k].iter().sum();
    (2.0 * c / fact).min(1.0)
}

/// The pairs of observations that are ordered the same way by `x` and `y` (concordant) and the opposite way (discordant); pairs tied
/// in either are in neither. Knight's algorithm: sorted by `(x, y)`, the discordant pairs are the strict inversions of `y`, counted
/// by a merge sort, and the concordant ones are what remains of the pairs tied in neither.
fn kendall_pairs(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len();
    if x.iter().chain(y).any(|v| v.is_nan()) {
        // comparisons with NaN order nothing: the pairs are counted one by one
        let (mut conc, mut disc) = (0.0_f64, 0.0_f64);
        for i in 0..n {
            for j in i + 1..n {
                let sx = if x[i] == x[j] {
                    0.0
                } else {
                    (x[i] - x[j]).signum()
                };
                let sy = if y[i] == y[j] {
                    0.0
                } else {
                    (y[i] - y[j]).signum()
                };
                let prod = sx * sy;
                if prod > 0.0 {
                    conc += 1.0;
                } else if prod < 0.0 {
                    disc += 1.0;
                }
            }
        }
        return (conc, disc);
    }
    let pairs = |c: u64| c * c.saturating_sub(1) / 2;
    let mut order: Vec<usize> = (0..n).collect();
    // no NaN here: -0 and 0 compare equal, as the tie counts below take them
    let cmp = |a: f64, b: f64| a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal);
    order.sort_by(|&i, &j| cmp(x[i], x[j]).then(cmp(y[i], y[j])));
    // pairs tied in x, and in both
    let (mut xtie, mut joint) = (0u64, 0u64);
    let (mut run_x, mut run_xy) = (0u64, 0u64);
    for k in 0..n {
        let same_x = k > 0 && x[order[k]] == x[order[k - 1]];
        let same_xy = same_x && y[order[k]] == y[order[k - 1]];
        if same_x {
            run_x += 1;
        } else {
            xtie += pairs(run_x);
            run_x = 1;
        }
        if same_xy {
            run_xy += 1;
        } else {
            joint += pairs(run_xy);
            run_xy = 1;
        }
    }
    xtie += pairs(run_x);
    joint += pairs(run_xy);
    // strict inversions of y in that order
    let mut v: Vec<f64> = order.iter().map(|&i| y[i]).collect();
    let mut buf = v.clone();
    let mut inversions = 0u64;
    let mut width = 1;
    while width < n {
        let mut lo = 0;
        while lo < n {
            let (mid, hi) = ((lo + width).min(n), (lo + 2 * width).min(n));
            let (mut i, mut j, mut k) = (lo, mid, lo);
            while i < mid && j < hi {
                if v[i] > v[j] {
                    inversions += (mid - i) as u64;
                    buf[k] = v[j];
                    j += 1;
                } else {
                    buf[k] = v[i];
                    i += 1;
                }
                k += 1;
            }
            buf[k..k + mid - i].copy_from_slice(&v[i..mid]);
            k += mid - i;
            buf[k..k + hi - j].copy_from_slice(&v[j..hi]);
            lo = hi;
        }
        std::mem::swap(&mut v, &mut buf);
        width *= 2;
    }
    // pairs tied in y, from the sorted values (v is sorted now)
    let mut ytie = 0u64;
    let mut run = 0u64;
    for k in 0..n {
        if k > 0 && v[k] == v[k - 1] {
            run += 1;
        } else {
            ytie += pairs(run);
            run = 1;
        }
    }
    ytie += pairs(run);
    let total = pairs(n as u64);
    let untied = total + joint - xtie - ytie;
    (untied.saturating_sub(inversions) as f64, inversions as f64)
}

/// `scipy.stats.kendalltau(x, y)`: Kendall's tau-b and the two-sided p-value (exact for small samples without ties).
///
/// # Errors
/// `ValueError` for samples of different lengths.
pub fn kendalltau(x: &[f64], y: &[f64]) -> Result<TestResult> {
    if x.len() != y.len() {
        return Err(value_error(
            "All inputs to `kendalltau` must be of the same size.",
        ));
    }
    let n = x.len();
    let (conc, disc) = kendall_pairs(x, y);
    let ties = |v: &[f64]| -> Vec<f64> {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = Vec::new();
        let mut i = 0;
        while i < s.len() {
            let mut j = i;
            while j < s.len() && s[j] == s[i] {
                j += 1;
            }
            if j - i > 1 {
                out.push((j - i) as f64);
            }
            i = j;
        }
        out
    };
    let (tx, ty) = (ties(x), ties(y));
    let nf = n as f64;
    let tot = nf * (nf - 1.0) / 2.0;
    let xtie: f64 = tx.iter().map(|t| t * (t - 1.0) / 2.0).sum();
    let ytie: f64 = ty.iter().map(|t| t * (t - 1.0) / 2.0).sum();
    if xtie == tot || ytie == tot {
        return Ok(TestResult {
            statistic: f64::NAN,
            pvalue: f64::NAN,
        });
    }
    let tau = ((conc - disc) / ((tot - xtie) * (tot - ytie)).sqrt()).clamp(-1.0, 1.0);
    let pvalue = if n <= 33 && tx.is_empty() && ty.is_empty() {
        kendall_exact_p(n, disc as usize)
    } else {
        let t3 = |v: &[f64], f: &dyn Fn(f64) -> f64| -> f64 { v.iter().map(|t| f(*t)).sum() };
        let x0 = t3(&tx, &|t| t * (t - 1.0) * (2.0 * t + 5.0));
        let y0 = t3(&ty, &|t| t * (t - 1.0) * (2.0 * t + 5.0));
        let x1 = t3(&tx, &|t| t * (t - 1.0) * (t - 2.0));
        let y1 = t3(&ty, &|t| t * (t - 1.0) * (t - 2.0));
        let x2 = t3(&tx, &|t| t * (t - 1.0));
        let y2 = t3(&ty, &|t| t * (t - 1.0));
        let var = (nf * (nf - 1.0) * (2.0 * nf + 5.0) - x0 - y0) / 18.0
            + x1 * y1 / (9.0 * nf * (nf - 1.0) * (nf - 2.0))
            + x2 * y2 / (2.0 * nf * (nf - 1.0));
        let z = (conc - disc) / var.sqrt();
        2.0 * sp::ndtr(-z.abs())
    };
    Ok(TestResult {
        statistic: tau,
        pvalue,
    })
}

/// The result of [`linregress`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinregressResult {
    /// The slope.
    pub slope: f64,
    /// The intercept.
    pub intercept: f64,
    /// The correlation coefficient.
    pub rvalue: f64,
    /// The two-sided p-value for the null hypothesis that the slope is zero.
    pub pvalue: f64,
    /// The standard error of the slope.
    pub stderr: f64,
    /// The standard error of the intercept.
    pub intercept_stderr: f64,
}

/// `scipy.stats.linregress(x, y)`.
///
/// # Errors
/// `ValueError` for samples of different lengths, fewer than two points, or all `x` equal.
pub fn linregress(x: &[f64], y: &[f64]) -> Result<LinregressResult> {
    if x.len() != y.len() {
        return Err(value_error("Inputs must have the same length."));
    }
    let n = x.len();
    if n < 2 {
        return Err(value_error("Inputs must not be empty."));
    }
    if x.iter().all(|v| *v == x[0]) {
        return Err(value_error(
            "Cannot calculate a linear regression if all x values are identical",
        ));
    }
    let nf = n as f64;
    let (xmean, ymean) = (mean(x), mean(y));
    let xm: Vec<f64> = x.iter().map(|v| v - xmean).collect();
    let ym: Vec<f64> = y.iter().map(|v| v - ymean).collect();
    let ssxm = xm.iter().map(|v| v * v).sum::<f64>() / nf;
    let ssym = ym.iter().map(|v| v * v).sum::<f64>() / nf;
    let ssxym = xm.iter().zip(&ym).map(|(a, b)| a * b).sum::<f64>() / nf;
    let r_den = (ssxm * ssym).sqrt();
    let r = if r_den == 0.0 {
        0.0
    } else {
        (ssxym / r_den).clamp(-1.0, 1.0)
    };
    let slope = ssxym / ssxm;
    let intercept = ymean - slope * xmean;
    if n == 2 {
        return Ok(LinregressResult {
            slope,
            intercept,
            rvalue: r,
            pvalue: 1.0,
            stderr: 0.0,
            intercept_stderr: 0.0,
        });
    }
    let df = nf - 2.0;
    let slope_stderr = ((1.0 - r * r) * ssym / ssxm / df).sqrt();
    let tiny = 1e-20;
    let t = r * (df / ((1.0 - r + tiny) * (1.0 + r + tiny))).sqrt();
    let pvalue = 2.0 * Frozen::new(StudentT { df }, 0.0, 1.0).sf(t.abs());
    let intercept_stderr = slope_stderr * (ssxm + xmean * xmean).sqrt();
    Ok(LinregressResult {
        slope,
        intercept,
        rvalue: r,
        pvalue,
        stderr: slope_stderr,
        intercept_stderr,
    })
}

/// Counts of the Mann-Whitney U statistic: `counts[u]` is the number of arrangements with statistic `u`.
fn mwu_counts(n1: usize, n2: usize) -> Vec<f64> {
    // f(m, n)[u]: number of ways, by the recurrence f(m, n)[u] = f(m - 1, n)[u - n] + f(m, n - 1)[u]
    let max_u = n1 * n2;
    let mut table = vec![vec![vec![0.0; max_u + 1]; n2 + 1]; n1 + 1];
    for m in 0..=n1 {
        for n in 0..=n2 {
            if m == 0 || n == 0 {
                table[m][n][0] = 1.0;
                continue;
            }
            for u in 0..=m * n {
                let a = if u >= n { table[m - 1][n][u - n] } else { 0.0 };
                let b = table[m][n - 1][u.min(m * (n - 1))] * f64::from(u8::from(u <= m * (n - 1)));
                table[m][n][u] = a + b;
            }
        }
    }
    table[n1][n2].clone()
}

/// `scipy.stats.mannwhitneyu(x, y, alternative)` with `use_continuity` and the automatic method: the statistic is `U` of `x`.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn mannwhitneyu(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    use_continuity: bool,
) -> Result<TestResult> {
    let (n1, n2) = (x.len(), y.len());
    if n1 == 0 || n2 == 0 {
        return Err(value_error(
            "Each sample must contain at least one observation.",
        ));
    }
    let mut all = x.to_vec();
    all.extend_from_slice(y);
    let ranks = rankdata(&all, RankMethod::Average);
    let r1: f64 = ranks[..n1].iter().sum();
    let (f1, f2) = (n1 as f64, n2 as f64);
    let u1 = r1 - f1 * (f1 + 1.0) / 2.0;
    let u2 = f1 * f2 - u1;
    let (u, factor) = match alternative {
        Alternative::Greater => (u1, 1.0),
        Alternative::Less => (u2, 1.0),
        Alternative::TwoSided => (u1.max(u2), 2.0),
    };
    let mut sorted = all.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let has_ties = sorted.windows(2).any(|w| w[0] == w[1]);
    let p = if n1.min(n2) <= 8 && n1.max(n2) <= 8 && !has_ties {
        let counts = mwu_counts(n1, n2);
        let total: f64 = counts.iter().sum();
        let upper: f64 = counts
            .iter()
            .enumerate()
            .filter(|(k, _)| *k as f64 >= u)
            .map(|(_, c)| c)
            .sum::<f64>()
            / total;
        (upper * factor).min(1.0)
    } else {
        let n = f1 + f2;
        let mu = f1 * f2 / 2.0;
        let mut tie_term = 0.0;
        let mut i = 0;
        while i < sorted.len() {
            let mut j = i;
            while j < sorted.len() && sorted[j] == sorted[i] {
                j += 1;
            }
            let t = (j - i) as f64;
            tie_term += t * t * t - t;
            i = j;
        }
        let s = (f1 * f2 / 12.0 * ((n + 1.0) - tie_term / (n * (n - 1.0)))).sqrt();
        let mut numerator = u - mu;
        if use_continuity {
            numerator -= 0.5;
        }
        let z = numerator / s;
        (sp::ndtr(-z) * factor).clamp(0.0, 1.0)
    };
    Ok(TestResult {
        statistic: u1,
        pvalue: p,
    })
}

/// How [`wilcoxon`] computes the p-value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WilcoxonMethod {
    /// Exact for up to 50 observations without ties or zeros, a permutation test up to 13 with them, otherwise asymptotic.
    #[default]
    Auto,
    /// The exact distribution (no ties or zeros).
    Exact,
    /// The normal approximation.
    Asymptotic,
}

/// `scipy.stats.wilcoxon(x, y, alternative, correction)` with zeros dropped (`zero_method='wilcox'`) and the automatic method: exact
/// for up to 50 observations without ties or zeros, a permutation test with ties or zeros up to 13 observations, otherwise the
/// normal approximation. The statistic is the smaller rank sum for the two-sided test and the positive rank sum otherwise.
///
/// # Errors
/// `ValueError` if the samples differ in length.
pub fn wilcoxon(
    x: &[f64],
    y: Option<&[f64]>,
    alternative: Alternative,
    correction: bool,
    method: WilcoxonMethod,
) -> Result<TestResult> {
    let d_all: Vec<f64> = match y {
        Some(y) => {
            if y.len() != x.len() {
                return Err(value_error(
                    "`x` and `y` must have the same length along `axis`.",
                ));
            }
            x.iter().zip(y).map(|(a, b)| a - b).collect()
        }
        None => x.to_vec(),
    };
    let total_len = d_all.len();
    let n_zero = d_all.iter().filter(|v| **v == 0.0).count();
    let d: Vec<f64> = d_all.into_iter().filter(|v| *v != 0.0).collect();
    let n = d.len();
    if n == 0 {
        return Ok(TestResult {
            statistic: f64::NAN,
            pvalue: f64::NAN,
        });
    }
    let abs: Vec<f64> = d.iter().map(|v| v.abs()).collect();
    let r = rankdata(&abs, RankMethod::Average);
    let r_plus: f64 = d
        .iter()
        .zip(&r)
        .filter(|(v, _)| **v > 0.0)
        .map(|(_, r)| r)
        .sum();
    let r_minus: f64 = d
        .iter()
        .zip(&r)
        .filter(|(v, _)| **v < 0.0)
        .map(|(_, r)| r)
        .sum();
    let mut sorted = abs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let has_ties = sorted.windows(2).any(|w| w[0] == w[1]);
    let nf = n as f64;
    let mn = nf * (nf + 1.0) * 0.25;
    let mut tie_corr = 0.0;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j < sorted.len() && sorted[j] == sorted[i] {
            j += 1;
        }
        let t = (j - i) as f64;
        if t > 1.0 {
            tie_corr += t * t * t - t;
        }
        i = j;
    }
    let se = ((nf * (nf + 1.0) * (2.0 * nf + 1.0) - tie_corr / 2.0) / 24.0).sqrt();
    let statistic = if alternative == Alternative::TwoSided {
        r_plus.min(r_minus)
    } else {
        r_plus
    };
    let (exact, permutation) = match method {
        WilcoxonMethod::Asymptotic => (false, false),
        WilcoxonMethod::Exact => (true, false),
        WilcoxonMethod::Auto => {
            let exact = total_len <= 50 && !(has_ties || n_zero > 0);
            (exact, !exact && total_len <= 13)
        }
    };
    let pvalue = if exact {
        let total = n * (n + 1) / 2;
        let mut counts = vec![0.0_f64; total + 1];
        counts[0] = 1.0;
        for k in 1..=n {
            for s in (k..=total).rev() {
                counts[s] += counts[s - k];
            }
        }
        let norm: f64 = counts.iter().sum();
        let cdf = |k: f64| -> f64 {
            counts
                .iter()
                .enumerate()
                .filter(|(s, _)| (*s as f64) <= k)
                .map(|(_, c)| c)
                .sum::<f64>()
                / norm
        };
        let sf = |k: f64| -> f64 {
            counts
                .iter()
                .enumerate()
                .filter(|(s, _)| (*s as f64) >= k)
                .map(|(_, c)| c)
                .sum::<f64>()
                / norm
        };
        match alternative {
            Alternative::Less => cdf(r_plus.ceil()),
            Alternative::Greater => sf(r_plus.floor()),
            Alternative::TwoSided => {
                (2.0 * sf(r_plus.floor()).min(cdf(r_plus.ceil()))).clamp(0.0, 1.0)
            }
        }
    } else if permutation {
        let gamma = (1e-14_f64).max((1e-14 * r_plus).abs());
        let (mut less, mut greater) = (0.0, 0.0);
        let patterns = 1usize << n;
        for mask in 0..patterns {
            let t: f64 = (0..n).filter(|k| mask >> k & 1 == 1).map(|k| r[k]).sum();
            if t <= r_plus + gamma {
                less += 1.0;
            }
            if t >= r_plus - gamma {
                greater += 1.0;
            }
        }
        let (pl, pg) = (less / patterns as f64, greater / patterns as f64);
        match alternative {
            Alternative::Less => pl,
            Alternative::Greater => pg,
            Alternative::TwoSided => (2.0 * pl.min(pg)).clamp(0.0, 1.0),
        }
    } else {
        let mut z = (r_plus - mn) / se;
        if correction {
            let sign = match alternative {
                Alternative::Greater => 1.0,
                Alternative::Less => -1.0,
                Alternative::TwoSided => {
                    if z > 0.0 {
                        1.0
                    } else if z < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                }
            };
            z -= sign * 0.5 / se;
        }
        match alternative {
            Alternative::Less => sp::ndtr(z),
            Alternative::Greater => sp::ndtr(-z),
            Alternative::TwoSided => 2.0 * sp::ndtr(-z.abs()),
        }
    };
    Ok(TestResult { statistic, pvalue })
}

/// `scipy.stats.kruskal(*samples)`: the Kruskal-Wallis H test.
///
/// # Errors
/// `ValueError` for fewer than two groups or all values identical.
pub fn kruskal(groups: &[&[f64]]) -> Result<TestResult> {
    let k = groups.len();
    if k < 2 {
        return Err(value_error("Need at least two groups in stats.kruskal()"));
    }
    let all: Vec<f64> = groups.iter().flat_map(|g| g.iter().copied()).collect();
    let n = all.len() as f64;
    let ranks = rankdata(&all, RankMethod::Average);
    let ties = tiecorrect(&ranks);
    if ties == 0.0 {
        return Err(value_error("All numbers are identical in kruskal"));
    }
    let mut start = 0;
    let mut h = 0.0;
    for g in groups {
        let rs: f64 = ranks[start..start + g.len()].iter().sum();
        h += rs * rs / g.len() as f64;
        start += g.len();
    }
    let h = (12.0 / (n * (n + 1.0)) * h - 3.0 * (n + 1.0)) / ties;
    Ok(TestResult {
        statistic: h,
        pvalue: Frozen::new(Chi2 { df: k as f64 - 1.0 }, 0.0, 1.0).sf(h),
    })
}

/// `scipy.stats.f_oneway(*samples)`: one-way analysis of variance.
///
/// # Errors
/// `ValueError` for fewer than two groups or an empty group.
pub fn f_oneway(groups: &[&[f64]]) -> Result<TestResult> {
    let k = groups.len();
    if k < 2 || groups.iter().any(|g| g.is_empty()) {
        return Err(value_error("At least two non-empty groups are required."));
    }
    let n_total: f64 = groups.iter().map(|g| g.len() as f64).sum();
    let all: Vec<f64> = groups.iter().flat_map(|g| g.iter().copied()).collect();
    let grand = mean(&all);
    let ss_between: f64 = groups
        .iter()
        .map(|g| g.len() as f64 * (mean(g) - grand).powi(2))
        .sum();
    let ss_within: f64 = groups
        .iter()
        .map(|g| {
            let m = mean(g);
            g.iter().map(|v| (v - m).powi(2)).sum::<f64>()
        })
        .sum();
    let dfbn = k as f64 - 1.0;
    let dfwn = n_total - k as f64;
    let f = (ss_between / dfbn) / (ss_within / dfwn);
    Ok(TestResult {
        statistic: f,
        pvalue: Frozen::new(
            FDist {
                dfn: dfbn,
                dfd: dfwn,
            },
            0.0,
            1.0,
        )
        .sf(f),
    })
}

/// `scipy.stats.bartlett(*samples)`: the test for equal variances.
///
/// # Errors
/// `ValueError` for fewer than two groups.
pub fn bartlett(groups: &[&[f64]]) -> Result<TestResult> {
    let k = groups.len();
    if k < 2 {
        return Err(value_error("Must enter at least two input sample vectors."));
    }
    let ni: Vec<f64> = groups.iter().map(|g| g.len() as f64).collect();
    let ssq: Vec<f64> = groups.iter().map(|g| var(g, 1)).collect();
    let ntot: f64 = ni.iter().sum();
    let kf = k as f64;
    let spooled: f64 = ni.iter().zip(&ssq).map(|(n, s)| (n - 1.0) * s).sum::<f64>() / (ntot - kf);
    let numer = (ntot - kf) * spooled.ln()
        - ni.iter()
            .zip(&ssq)
            .map(|(n, s)| (n - 1.0) * s.ln())
            .sum::<f64>();
    let denom = 1.0
        + 1.0 / (3.0 * (kf - 1.0))
            * (ni.iter().map(|n| 1.0 / (n - 1.0)).sum::<f64>() - 1.0 / (ntot - kf));
    let t = numer / denom;
    Ok(TestResult {
        statistic: t,
        pvalue: Frozen::new(Chi2 { df: kf - 1.0 }, 0.0, 1.0).sf(t),
    })
}

/// The centre used by [`levene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeveneCenter {
    /// The median (Brown-Forsythe).
    Median,
    /// The mean.
    Mean,
}

/// `scipy.stats.levene(*samples, center)`.
///
/// # Errors
/// `ValueError` for fewer than two groups.
pub fn levene(groups: &[&[f64]], center: LeveneCenter) -> Result<TestResult> {
    let k = groups.len();
    if k < 2 {
        return Err(value_error("Must enter at least two input sample vectors."));
    }
    let ni: Vec<f64> = groups.iter().map(|g| g.len() as f64).collect();
    let n: f64 = ni.iter().sum();
    let z: Vec<Vec<f64>> = groups
        .iter()
        .map(|g| {
            let c = match center {
                LeveneCenter::Median => median(g),
                LeveneCenter::Mean => mean(g),
            };
            g.iter().map(|v| (v - c).abs()).collect()
        })
        .collect();
    let zbari: Vec<f64> = z.iter().map(|v| mean(v)).collect();
    let zbar = z.iter().zip(&ni).map(|(v, n)| mean(v) * n).sum::<f64>() / n;
    let dvar: f64 = ni
        .iter()
        .zip(&zbari)
        .map(|(n, zb)| n * (zb - zbar).powi(2))
        .sum();
    let dsum: f64 = z
        .iter()
        .zip(&zbari)
        .map(|(v, zb)| v.iter().map(|x| (x - zb).powi(2)).sum::<f64>())
        .sum();
    let kf = k as f64;
    let w = (n - kf) / (kf - 1.0) * dvar / dsum;
    Ok(TestResult {
        statistic: w,
        pvalue: Frozen::new(
            FDist {
                dfn: kf - 1.0,
                dfd: n - kf,
            },
            0.0,
            1.0,
        )
        .sf(w),
    })
}

/// `scipy.stats.skewtest(a)`: the test that the skewness is that of a normal distribution.
///
/// # Errors
/// `ValueError` for fewer than 8 observations.
pub fn skewtest(a: &[f64]) -> Result<TestResult> {
    let n = a.len() as f64;
    if a.len() < 8 {
        return Err(value_error(format!(
            "skewtest is not valid with less than 8 samples; {} samples were given.",
            a.len()
        )));
    }
    let b2 = skew(a, true);
    let mut y = b2 * (((n + 1.0) * (n + 3.0)) / (6.0 * (n - 2.0))).sqrt();
    let beta2 = (3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0))
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w2 = -1.0 + (2.0 * (beta2 - 1.0)).sqrt();
    let delta = 1.0 / (0.5 * w2.ln()).sqrt();
    let alpha = (2.0 / (w2 - 1.0)).sqrt();
    if y == 0.0 {
        y = 1.0;
    }
    let z = delta * (y / alpha + ((y / alpha).powi(2) + 1.0).sqrt()).ln();
    Ok(TestResult {
        statistic: z,
        pvalue: 2.0 * sp::ndtr(-z.abs()),
    })
}

/// `scipy.stats.kurtosistest(a)`: the test that the kurtosis is that of a normal distribution.
///
/// # Errors
/// `ValueError` for fewer than 5 observations.
pub fn kurtosistest(a: &[f64]) -> Result<TestResult> {
    let n = a.len() as f64;
    if a.len() < 5 {
        return Err(value_error(format!(
            "kurtosistest requires at least 5 observations; {} observations were given.",
            a.len()
        )));
    }
    let b2 = kurtosis(a, false, true);
    let e = 3.0 * (n - 1.0) / (n + 1.0);
    let varb2 = 24.0 * n * (n - 2.0) * (n - 3.0) / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0));
    let x = (b2 - e) / varb2.sqrt();
    let sqrtbeta1 = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0))
        * ((6.0 * (n + 3.0) * (n + 5.0)) / (n * (n - 2.0) * (n - 3.0))).sqrt();
    let aa =
        6.0 + 8.0 / sqrtbeta1 * (2.0 / sqrtbeta1 + (1.0 + 4.0 / (sqrtbeta1 * sqrtbeta1)).sqrt());
    let term1 = 1.0 - 2.0 / (9.0 * aa);
    let denom = 1.0 + x * (2.0 / (aa - 4.0)).sqrt();
    let term2 = if denom == 0.0 {
        f64::NAN
    } else {
        denom.signum() * ((1.0 - 2.0 / aa) / denom.abs()).powf(1.0 / 3.0)
    };
    let z = (term1 - term2) / (2.0 / (9.0 * aa)).sqrt();
    Ok(TestResult {
        statistic: z,
        pvalue: 2.0 * sp::ndtr(-z.abs()),
    })
}

/// `scipy.stats.normaltest(a)`: D'Agostino and Pearson's omnibus test of normality.
///
/// # Errors
/// As [`skewtest`] and [`kurtosistest`].
pub fn normaltest(a: &[f64]) -> Result<TestResult> {
    let s = skewtest(a)?.statistic;
    let k = kurtosistest(a)?.statistic;
    let k2 = s * s + k * k;
    Ok(TestResult {
        statistic: k2,
        pvalue: Frozen::new(Chi2 { df: 2.0 }, 0.0, 1.0).sf(k2),
    })
}

/// `scipy.stats.jarque_bera(x)`.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn jarque_bera(x: &[f64]) -> Result<TestResult> {
    if x.is_empty() {
        return Err(value_error("At least one observation is required."));
    }
    let n = x.len() as f64;
    let mu = mean(x);
    let d: Vec<f64> = x.iter().map(|v| v - mu).collect();
    let m2 = d.iter().map(|v| v * v).sum::<f64>() / n;
    let skewness = (d.iter().map(|v| v.powi(3)).sum::<f64>() / n) / m2.powf(1.5);
    let kurt = (d.iter().map(|v| v.powi(4)).sum::<f64>() / n) / (m2 * m2);
    let jb = n / 6.0 * (skewness * skewness + (kurt - 3.0).powi(2) / 4.0);
    Ok(TestResult {
        statistic: jb,
        pvalue: Frozen::new(Chi2 { df: 2.0 }, 0.0, 1.0).sf(jb),
    })
}

/// Royston's polynomial (`poly` of AS R94): `cc[0] + cc[1] x + cc[2] x^2 + ...`.
fn royston_poly(cc: &[f64], x: f64) -> f64 {
    cc.iter().rev().fold(0.0, |acc, &c| acc * x + c)
}

/// `scipy.stats.shapiro(x)`: the Shapiro-Wilk test of normality (Royston's AS R94).
///
/// # Errors
/// `ValueError` for fewer than three observations or a sample with no range.
pub fn shapiro(x: &[f64]) -> Result<TestResult> {
    let n = x.len();
    if n < 3 {
        return Err(value_error("Data must be at least length 3."));
    }
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    let range = v[n - 1] - v[0];
    if range < 1e-19 {
        return Err(value_error("Range is zero (all values are equal)."));
    }
    let nf = n as f64;
    let nn2 = n / 2;
    let mut a = vec![0.0; nn2];
    if n == 3 {
        a[0] = 0.5f64.sqrt();
    } else {
        let c1 = [0.0, 0.221_157, -0.147_981, -2.071_19, 4.434_685, -2.706_056];
        let c2 = [
            0.0, 0.042_981, -0.293_762, -1.752_461, 5.682_633, -3.582_633,
        ];
        let an25 = nf + 0.25;
        let m: Vec<f64> = (1..=nn2)
            .map(|i| crate::special::ndtri((i as f64 - 0.375) / an25))
            .collect();
        let summ2 = 2.0 * m.iter().map(|v| v * v).sum::<f64>();
        let ssumm2 = summ2.sqrt();
        let rsn = 1.0 / nf.sqrt();
        let a1 = royston_poly(&c1, rsn) - m[0] / ssumm2;
        let (start, fac) = if n > 5 {
            let a2 = -m[1] / ssumm2 + royston_poly(&c2, rsn);
            a[1] = a2;
            (
                2,
                ((summ2 - 2.0 * m[0] * m[0] - 2.0 * m[1] * m[1])
                    / (1.0 - 2.0 * a1 * a1 - 2.0 * a2 * a2))
                    .sqrt(),
            )
        } else {
            (
                1,
                ((summ2 - 2.0 * m[0] * m[0]) / (1.0 - 2.0 * a1 * a1)).sqrt(),
            )
        };
        a[0] = a1;
        for i in start..nn2 {
            a[i] = -m[i] / fac;
        }
    }
    let mean_v = v.iter().sum::<f64>() / nf;
    let ss: f64 = v.iter().map(|t| (t - mean_v).powi(2)).sum();
    let num: f64 = (0..nn2).map(|i| a[i] * (v[n - 1 - i] - v[i])).sum();
    let w = (num * num / ss).min(1.0);
    let w1 = 1.0 - w;
    let pvalue = if n == 3 {
        let pi6 = 6.0 / std::f64::consts::PI;
        let stqr = std::f64::consts::FRAC_PI_3;
        (pi6 * (w.sqrt().asin() - stqr)).max(0.0)
    } else {
        let y = w1.ln();
        let xx = nf.ln();
        let (m, s, y) = if n <= 11 {
            let gamma = royston_poly(&[-2.273, 0.459], nf);
            if y >= gamma {
                return Ok(TestResult {
                    statistic: w,
                    pvalue: 1e-99,
                });
            }
            (
                royston_poly(&[0.544, -0.399_78, 0.025_054, -6.714e-4], nf),
                royston_poly(&[1.3822, -0.778_57, 0.062_767, -0.002_032_2], nf).exp(),
                -(gamma - y).ln(),
            )
        } else {
            (
                royston_poly(&[-1.5861, -0.310_82, -0.083_751, 0.003_891_5], xx),
                royston_poly(&[-0.4803, -0.082_676, 0.003_030_2], xx).exp(),
                y,
            )
        };
        1.0 - crate::special::ndtr((y - m) / s)
    };
    Ok(TestResult {
        statistic: w,
        pvalue,
    })
}

/// `scipy.stats.friedmanchisquare(*samples)`: the Friedman test of repeated measures.
///
/// # Errors
/// `ValueError` for fewer than three samples or samples of different lengths.
pub fn friedmanchisquare(samples: &[&[f64]]) -> Result<TestResult> {
    let k = samples.len();
    if k < 3 {
        return Err(value_error(
            "At least 3 sets of samples must be given for Friedman test",
        ));
    }
    let n = samples[0].len();
    if samples.iter().any(|s| s.len() != n) {
        return Err(value_error("Unequal N in friedmanchisquare.  Aborting."));
    }
    let (kf, nf) = (k as f64, n as f64);
    let mut sums = vec![0.0; k];
    let mut ties = 0.0;
    for i in 0..n {
        let row: Vec<f64> = samples.iter().map(|s| s[i]).collect();
        let ranks = rankdata(&row, RankMethod::Average);
        for (j, r) in ranks.iter().enumerate() {
            sums[j] += r;
        }
        let mut sorted_row = row;
        sorted_row.sort_by(f64::total_cmp);
        let mut run = 1.0;
        for w in 1..=sorted_row.len() {
            if w < sorted_row.len() && sorted_row[w] == sorted_row[w - 1] {
                run += 1.0;
            } else {
                if run > 1.0 {
                    ties += run * (run * run - 1.0);
                }
                run = 1.0;
            }
        }
    }
    let c = 1.0 - ties / (kf * (kf * kf - 1.0) * nf);
    let ssbn: f64 = sums.iter().map(|v| v * v).sum();
    let chisq = (12.0 / (kf * nf * (kf + 1.0)) * ssbn - 3.0 * nf * (kf + 1.0)) / c;
    Ok(TestResult {
        statistic: chisq,
        pvalue: Frozen::new(Chi2 { df: kf - 1.0 }, 0.0, 1.0).sf(chisq),
    })
}

/// The Theil-Sen estimate of `scipy.stats.theilslopes` (method `separate`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TheilSlopes {
    /// The median slope.
    pub slope: f64,
    /// The intercept.
    pub intercept: f64,
    /// The lower end of the confidence interval of the slope.
    pub low_slope: f64,
    /// The upper end of the confidence interval of the slope.
    pub high_slope: f64,
}

/// `scipy.stats.theilslopes(y, x, alpha)` (`x = 0, 1, ...` when `None`).
///
/// # Errors
/// `ValueError` for lengths that differ or fewer than two points.
pub fn theilslopes(y: &[f64], x: Option<&[f64]>, alpha: f64) -> Result<TheilSlopes> {
    let n = y.len();
    let xs: Vec<f64> = x.map_or_else(|| (0..n).map(|i| i as f64).collect(), <[f64]>::to_vec);
    if xs.len() != n {
        return Err(value_error(
            "Array shapes are incompatible for broadcasting.",
        ));
    }
    let mut slopes = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let dx = xs[i] - xs[j];
            if dx > 0.0 {
                slopes.push((y[i] - y[j]) / dx);
            }
        }
    }
    if slopes.is_empty() {
        return Err(value_error("Need at least two distinct x values"));
    }
    let slope = median(&slopes);
    let intercept = median(y) - slope * median(&xs);
    let alpha = if alpha > 0.5 { 1.0 - alpha } else { alpha };
    let z = sp::ndtri(alpha / 2.0);
    let reps = |v: &[f64]| -> f64 {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        let (mut total, mut run) = (0.0, 1.0);
        for w in 1..=s.len() {
            if w < s.len() && s[w] == s[w - 1] {
                run += 1.0;
            } else {
                if run > 1.0 {
                    total += run * (run - 1.0) * (2.0 * run + 5.0);
                }
                run = 1.0;
            }
        }
        total
    };
    let nt = slopes.len() as f64;
    let nyf = n as f64;
    let sigsq = (nyf * (nyf - 1.0) * (2.0 * nyf + 5.0) - reps(&xs) - reps(y)) / 18.0;
    let sigma = sigsq.sqrt();
    let ru = (((nt - z * sigma) / 2.0).round_ties_even() as i64).min(slopes.len() as i64 - 1);
    let rl = ((((nt + z * sigma) / 2.0).round_ties_even() as i64) - 1).max(0);
    slopes.sort_by(f64::total_cmp);
    Ok(TheilSlopes {
        slope,
        intercept,
        low_slope: slopes[rl as usize],
        high_slope: slopes[ru.max(0) as usize],
    })
}

/// `scipy.stats.ranksums(x, y)`: the Wilcoxon rank-sum test (normal approximation, two-sided).
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn ranksums(x: &[f64], y: &[f64]) -> Result<TestResult> {
    if x.is_empty() || y.is_empty() {
        return Err(value_error("Samples must not be empty"));
    }
    let (n1, n2) = (x.len() as f64, y.len() as f64);
    let all: Vec<f64> = x.iter().chain(y).copied().collect();
    let ranks = rankdata(&all, RankMethod::Average);
    let s: f64 = ranks[..x.len()].iter().sum();
    let z = (s - n1 * (n1 + n2 + 1.0) / 2.0) / (n1 * n2 * (n1 + n2 + 1.0) / 12.0).sqrt();
    Ok(TestResult {
        statistic: z,
        pvalue: 2.0 * Frozen::new(Norm, 0.0, 1.0).sf(z.abs()),
    })
}

/// `scipy.stats.mood(x, y)`: Mood's two-sample test of scale (two-sided, with Mielke's correction for ties).
///
/// # Errors
/// `ValueError` for fewer than three observations in all.
pub fn mood(x: &[f64], y: &[f64]) -> Result<TestResult> {
    let (m, n) = (x.len() as f64, y.len() as f64);
    let big_n = m + n;
    if x.is_empty() || y.is_empty() || big_n < 3.0 {
        return Err(value_error("Not enough observations."));
    }
    // the pooled sample in order, each value tagged with whether it came from x
    let mut pooled: Vec<(f64, bool)> = x.iter().map(|&v| (v, true)).collect();
    pooled.extend(y.iter().map(|&v| (v, false)));
    pooled.sort_by(|a, b| a.0.total_cmp(&b.0));
    let c = (big_n + 1.0) / 2.0;
    let e0 = m * (big_n * big_n - 1.0) / 12.0;
    let (mut stat, mut tie_sum, mut start, mut any_ties) = (0.0, 0.0, 0usize, false);
    while start < pooled.len() {
        let mut end = start + 1;
        while end < pooled.len() && pooled[end].0 == pooled[start].0 {
            end += 1;
        }
        let t = (end - start) as f64;
        any_ties |= t > 1.0;
        let in_x = pooled[start..end].iter().filter(|p| p.1).count() as f64;
        let phi: f64 = (start + 1..=end)
            .map(|i| (i as f64 - c).powi(2))
            .sum::<f64>()
            / t;
        stat += in_x * phi;
        let (s_prev, s_cur) = (start as f64, end as f64);
        tie_sum += t * (t * t - 1.0) * (t * t - 4.0 + 15.0 * (big_n - s_cur - s_prev).powi(2));
        start = end;
    }
    let var_m = if any_ties {
        m * n * (big_n + 1.0) * (big_n * big_n - 4.0) / 180.0
            - m * n / (180.0 * big_n * (big_n - 1.0)) * tie_sum
    } else {
        m * n * (big_n + 1.0) * (big_n + 2.0) * (big_n - 2.0) / 180.0
    };
    let z = (stat - e0) / var_m.sqrt();
    Ok(TestResult {
        statistic: z,
        pvalue: 2.0 * Frozen::new(Norm, 0.0, 1.0).sf(z.abs()),
    })
}

/// `scipy.stats.fligner(*samples, center)`: the Fligner-Killeen test of equal variances (`center` is `Median` or `Mean`).
///
/// # Errors
/// `ValueError` for fewer than two samples or an empty sample.
pub fn fligner(groups: &[&[f64]], center: LeveneCenter) -> Result<TestResult> {
    let k = groups.len();
    if k < 2 {
        return Err(value_error("Must enter at least two input sample vectors."));
    }
    if groups.iter().any(|g| g.is_empty()) {
        return Err(value_error("Samples must not be empty"));
    }
    let mut z: Vec<f64> = Vec::new();
    for g in groups {
        let c = match center {
            LeveneCenter::Median => median(g),
            _ => mean(g),
        };
        z.extend(g.iter().map(|v| (v - c).abs()));
    }
    let n = z.len() as f64;
    let ranks = rankdata(&z, RankMethod::Average);
    let a: Vec<f64> = ranks
        .iter()
        .map(|r| sp::ndtri(r / (2.0 * (n + 1.0)) + 0.5))
        .collect();
    let anbar = mean(&a);
    let varsq = var(&a, 1);
    let mut start = 0;
    let mut stat = 0.0;
    for g in groups {
        let ai = mean(&a[start..start + g.len()]);
        stat += g.len() as f64 * (ai - anbar).powi(2);
        start += g.len();
    }
    stat /= varsq;
    Ok(TestResult {
        statistic: stat,
        pvalue: Frozen::new(Chi2 { df: k as f64 - 1.0 }, 0.0, 1.0).sf(stat),
    })
}

/// `scipy.stats.pointbiserialr(x, y)`: the Pearson correlation of a binary and a continuous variable.
///
/// # Errors
/// As [`pearsonr`].
pub fn pointbiserialr(x: &[f64], y: &[f64]) -> Result<TestResult> {
    pearsonr(x, y)
}

/// `scipy.stats.siegelslopes(y, x)` (method `hierarchical`): the repeated-medians slope and intercept.
///
/// # Errors
/// `ValueError` for lengths that differ or no two distinct `x`.
pub fn siegelslopes(y: &[f64], x: Option<&[f64]>) -> Result<(f64, f64)> {
    let n = y.len();
    let xs: Vec<f64> = x.map_or_else(|| (0..n).map(|i| i as f64).collect(), <[f64]>::to_vec);
    if xs.len() != n {
        return Err(value_error(
            "Array shapes are incompatible for broadcasting.",
        ));
    }
    let mut per_point = Vec::new();
    for j in 0..n {
        let slopes: Vec<f64> = (0..n)
            .filter(|&i| xs[i] != xs[j])
            .map(|i| (y[i] - y[j]) / (xs[i] - xs[j]))
            .collect();
        if !slopes.is_empty() {
            per_point.push(median(&slopes));
        }
    }
    if per_point.is_empty() {
        return Err(value_error("Need at least two distinct x values"));
    }
    let slope = median(&per_point);
    let resid: Vec<f64> = (0..n).map(|i| y[i] - slope * xs[i]).collect();
    Ok((slope, median(&resid)))
}

/// The `p`-th root of the integral of `|U - V|^p` over the empirical distribution functions (SciPy's `_cdf_distance`).
fn cdf_distance(p: f64, u: &[f64], v: &[f64]) -> Result<f64> {
    if u.is_empty() || v.is_empty() {
        return Err(value_error("Distribution can't be empty."));
    }
    let mut us = u.to_vec();
    let mut vs = v.to_vec();
    us.sort_by(f64::total_cmp);
    vs.sort_by(f64::total_cmp);
    let mut all: Vec<f64> = us.iter().chain(&vs).copied().collect();
    all.sort_by(f64::total_cmp);
    let mut total = 0.0;
    for w in all.windows(2) {
        let (x, delta) = (w[0], w[1] - w[0]);
        let cu = us.partition_point(|&a| a <= x) as f64 / us.len() as f64;
        let cv = vs.partition_point(|&a| a <= x) as f64 / vs.len() as f64;
        total += (cu - cv).abs().powf(p) * delta;
    }
    Ok(total.powf(1.0 / p))
}

/// `scipy.stats.wasserstein_distance(u_values, v_values)` (unweighted): the first Wasserstein distance between two samples.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn wasserstein_distance(u: &[f64], v: &[f64]) -> Result<f64> {
    cdf_distance(1.0, u, v)
}

/// `scipy.stats.energy_distance(u_values, v_values)` (unweighted).
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn energy_distance(u: &[f64], v: &[f64]) -> Result<f64> {
    Ok(2f64.sqrt() * cdf_distance(2.0, u, v)?)
}

/// `scipy.stats.binomtest(k, n, p, alternative)`: the exact test of the success probability. Returns the proportion estimate `k / n`
/// as the statistic.
///
/// # Errors
/// `ValueError` for `k > n`, `n < 1`, or `p` outside `[0, 1]`.
pub fn binomtest(k: u64, n: u64, p: f64, alternative: Alternative) -> Result<TestResult> {
    if n < 1 {
        return Err(value_error("n must be an integer greater than 0."));
    }
    if k > n {
        return Err(value_error(format!(
            "k ({k}) must not be greater than n ({n})."
        )));
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(value_error("p must be in range [0,1]"));
    }
    let (kf, nf) = (k as f64, n as f64);
    let d = FrozenDiscrete::new(Binom { n: nf, p }, 0.0);
    let pvalue = match alternative {
        Alternative::Less => d.cdf(kf),
        Alternative::Greater => d.sf(kf - 1.0),
        Alternative::TwoSided => {
            let dk = d.pmf(kf);
            let rerr = 1.0 + 1e-7;
            let mut total = 0.0;
            for i in 0..=n {
                let pm = d.pmf(i as f64);
                if pm <= dk * rerr {
                    total += pm;
                }
            }
            total.min(1.0)
        }
    };
    Ok(TestResult {
        statistic: kf / nf,
        pvalue,
    })
}

/// The standard normal distribution as a [`Frozen`] for use in tests.
#[must_use]
pub fn standard_normal() -> Frozen<Norm> {
    Frozen::new(Norm, 0.0, 1.0)
}
