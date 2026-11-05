//! `scipy.stats.contingency`: `margins`, `expected_freq`, `association`, `crosstab`, `relative_risk` and `odds_ratio` (with the
//! non-central hypergeometric distribution `nchypergeom_fisher` behind the conditional odds ratio).

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use super::discrete::DiscreteDist;
use super::tests::{Alternative, chi2_contingency};
use crate::integrate::quad_with;
use crate::optimize::brentq;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The sums of a C-ordered array of the given `shape` over all axes but one, for each axis (`scipy.stats.contingency.margins`).
///
/// # Errors
/// `ValueError` when the data does not fill the shape.
pub fn margins(data: &[f64], shape: &[usize]) -> Result<Vec<Vec<f64>>> {
    if shape.iter().product::<usize>() != data.len() {
        return Err(value_error("the data does not match the shape"));
    }
    let mut out: Vec<Vec<f64>> = shape.iter().map(|&n| vec![0.0; n]).collect();
    let mut index = vec![0usize; shape.len()];
    for &v in data {
        for (k, &i) in index.iter().enumerate() {
            out[k][i] += v;
        }
        for k in (0..shape.len()).rev() {
            index[k] += 1;
            if index[k] < shape[k] {
                break;
            }
            index[k] = 0;
        }
    }
    Ok(out)
}

/// The expected frequencies under independence, in the layout of `data` (`scipy.stats.contingency.expected_freq`).
///
/// # Errors
/// `ValueError` when the data does not fill the shape.
pub fn expected_freq(data: &[f64], shape: &[usize]) -> Result<Vec<f64>> {
    let marg = margins(data, shape)?;
    let total: f64 = data.iter().sum();
    let d = shape.len() as i32;
    let mut index = vec![0usize; shape.len()];
    let mut out = Vec::with_capacity(data.len());
    for _ in 0..data.len() {
        let prod: f64 = index.iter().enumerate().map(|(k, &i)| marg[k][i]).product();
        out.push(prod / total.powi(d - 1));
        for k in (0..shape.len()).rev() {
            index[k] += 1;
            if index[k] < shape[k] {
                break;
            }
            index[k] = 0;
        }
    }
    Ok(out)
}

/// The measure of association of `scipy.stats.contingency.association`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssociationMethod {
    /// Cramer's V.
    Cramer,
    /// Tschuprow's T.
    Tschuprow,
    /// Pearson's contingency coefficient.
    Pearson,
}

/// `scipy.stats.contingency.association(observed, method, correction)`.
///
/// # Errors
/// `ValueError` for a table `chi2_contingency` rejects.
pub fn association(
    observed: &[Vec<f64>],
    method: AssociationMethod,
    correction: bool,
) -> Result<f64> {
    let chi2 = chi2_contingency(observed, correction)?;
    let total: f64 = observed.iter().flatten().sum();
    let phi2 = chi2.statistic / total;
    let (rows, cols) = (observed.len() as f64, observed[0].len() as f64);
    let value = match method {
        AssociationMethod::Cramer => phi2 / (cols - 1.0).min(rows - 1.0),
        AssociationMethod::Tschuprow => phi2 / ((rows - 1.0) * (cols - 1.0)).sqrt(),
        AssociationMethod::Pearson => phi2 / (1.0 + phi2),
    };
    Ok(value.sqrt())
}

/// The result of [`crosstab`].
#[derive(Clone, Debug, PartialEq)]
pub struct Crosstab {
    /// The sorted unique values of each argument.
    pub levels: Vec<Vec<f64>>,
    /// The shape of the table (the number of levels of each argument).
    pub shape: Vec<usize>,
    /// The counts, C-ordered.
    pub counts: Vec<f64>,
}

/// `scipy.stats.contingency.crosstab(*args)`: the contingency table of the observed combinations.
///
/// # Errors
/// `ValueError` for no arguments or arguments of different lengths.
pub fn crosstab(args: &[&[f64]]) -> Result<Crosstab> {
    if args.is_empty() {
        return Err(value_error("At least one input sequence is required."));
    }
    let n = args[0].len();
    if args.iter().any(|a| a.len() != n) {
        return Err(value_error(
            "All input sequences must have the same length.",
        ));
    }
    let levels: Vec<Vec<f64>> = args
        .iter()
        .map(|a| {
            let mut u = a.to_vec();
            u.sort_by(f64::total_cmp);
            u.dedup();
            u
        })
        .collect();
    let shape: Vec<usize> = levels.iter().map(Vec::len).collect();
    let mut counts = vec![0.0; shape.iter().product()];
    for i in 0..n {
        let mut flat = 0;
        for (k, a) in args.iter().enumerate() {
            let pos = levels[k].partition_point(|v| *v < a[i]);
            flat = flat * shape[k] + pos;
        }
        counts[flat] += 1.0;
    }
    Ok(Crosstab {
        levels,
        shape,
        counts,
    })
}

/// The result of [`relative_risk`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativeRisk {
    /// The relative risk.
    pub relative_risk: f64,
    exposed_cases: f64,
    exposed_total: f64,
    control_cases: f64,
    control_total: f64,
}

impl RelativeRisk {
    /// The Katz confidence interval `(low, high)` for the relative risk.
    ///
    /// # Errors
    /// `ValueError` unless `confidence_level` is in `[0, 1]`.
    pub fn confidence_interval(&self, confidence_level: f64) -> Result<(f64, f64)> {
        if !(0.0..=1.0).contains(&confidence_level) {
            return Err(value_error(
                "confidence_level must be in the interval [0, 1].",
            ));
        }
        if self.exposed_cases == 0.0 && self.control_cases == 0.0 {
            return Ok((f64::NAN, f64::NAN));
        }
        if self.exposed_cases == 0.0 {
            return Ok((0.0, f64::NAN));
        }
        if self.control_cases == 0.0 {
            return Ok((f64::NAN, f64::INFINITY));
        }
        let alpha = 1.0 - confidence_level;
        let z = sp::ndtri(1.0 - alpha / 2.0);
        let se = (1.0 / self.exposed_cases - 1.0 / self.exposed_total + 1.0 / self.control_cases
            - 1.0 / self.control_total)
            .sqrt();
        let delta = z * se;
        Ok((
            self.relative_risk * (-delta).exp(),
            self.relative_risk * delta.exp(),
        ))
    }
}

/// `scipy.stats.contingency.relative_risk(exposed_cases, exposed_total, control_cases, control_total)`.
///
/// # Errors
/// `ValueError` for negative counts, a zero total, or cases above the total.
pub fn relative_risk(
    exposed_cases: u64,
    exposed_total: u64,
    control_cases: u64,
    control_total: u64,
) -> Result<RelativeRisk> {
    if exposed_total < 1 || control_total < 1 {
        return Err(value_error("totals must be positive."));
    }
    if exposed_cases > exposed_total {
        return Err(value_error("exposed_cases must not exceed exposed_total."));
    }
    if control_cases > control_total {
        return Err(value_error("control_cases must not exceed control_total."));
    }
    let rr = if exposed_cases == 0 && control_cases == 0 {
        f64::NAN
    } else if exposed_cases == 0 {
        0.0
    } else if control_cases == 0 {
        f64::INFINITY
    } else {
        (exposed_cases as f64 / exposed_total as f64)
            / (control_cases as f64 / control_total as f64)
    };
    Ok(RelativeRisk {
        relative_risk: rr,
        exposed_cases: exposed_cases as f64,
        exposed_total: exposed_total as f64,
        control_cases: control_cases as f64,
        control_total: control_total as f64,
    })
}

/// `scipy.stats.nchypergeom_fisher(M, n, N, odds)`: Fisher's non-central hypergeometric distribution.
#[derive(Clone, Copy, Debug)]
pub struct NcHypergeomFisher {
    /// The population size.
    pub big_m: f64,
    /// The number of type-I objects.
    pub n: f64,
    /// The number of draws.
    pub big_n: f64,
    /// The odds ratio.
    pub odds: f64,
}

impl NcHypergeomFisher {
    fn bounds(&self) -> (f64, f64) {
        (
            (self.big_n - (self.big_m - self.n)).max(0.0),
            self.n.min(self.big_n),
        )
    }

    /// The log of the unnormalised mass at `k`.
    fn log_weight(&self, k: f64) -> f64 {
        let lnc =
            |a: f64, b: f64| sp::gammaln(a + 1.0) - sp::gammaln(b + 1.0) - sp::gammaln(a - b + 1.0);
        lnc(self.n, k) + lnc(self.big_m - self.n, self.big_n - k) + k * self.odds.ln()
    }

    /// The normalised masses over the support `lo..=hi`.
    fn masses(&self) -> Vec<f64> {
        let (lo, hi) = self.bounds();
        let logs: Vec<f64> = (lo as i64..=hi as i64)
            .map(|k| self.log_weight(k as f64))
            .collect();
        let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = logs.iter().map(|l| (l - top).exp()).collect();
        let total: f64 = w.iter().sum();
        w.iter().map(|v| v / total).collect()
    }

    /// The mean `sum k pmf(k)`.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let (lo, _) = self.bounds();
        self.masses()
            .iter()
            .enumerate()
            .map(|(i, p)| (lo + i as f64) * p)
            .sum()
    }
}

impl DiscreteDist for NcHypergeomFisher {
    fn args_ok(&self) -> bool {
        let (m, n, nn) = (self.big_m, self.n, self.big_n);
        self.odds > 0.0 && m >= 0.0 && n >= 0.0 && n <= m && nn >= 0.0 && nn <= m
    }
    fn support(&self) -> (f64, f64) {
        self.bounds()
    }
    fn pmf0(&self, k: f64) -> f64 {
        let (lo, hi) = self.bounds();
        if k < lo || k > hi {
            return 0.0;
        }
        self.masses()[(k - lo) as usize]
    }
    fn cdf0(&self, k: f64) -> f64 {
        let (lo, hi) = self.bounds();
        if k < lo {
            return 0.0;
        }
        let m = self.masses();
        let upto = ((k.min(hi) - lo) as usize) + 1;
        m[..upto].iter().sum::<f64>().min(1.0)
    }
    fn sf0(&self, k: f64) -> f64 {
        let (lo, hi) = self.bounds();
        if k < lo {
            return 1.0;
        }
        if k >= hi {
            return 0.0;
        }
        let m = self.masses();
        m[((k - lo) as usize) + 1..].iter().sum::<f64>().min(1.0)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (lo, _) = self.bounds();
        let m = self.masses();
        let mut raw = [0.0; 4];
        for (i, p) in m.iter().enumerate() {
            let k = lo + i as f64;
            for (j, r) in raw.iter_mut().enumerate() {
                *r += p * k.powi(j as i32 + 1);
            }
        }
        super::discrete::from_raw(raw[0], raw[1], raw[2], raw[3])
    }
}

/// `scipy.stats.nchypergeom_wallenius(M, n, N, odds)`: Wallenius' non-central hypergeometric distribution.
#[derive(Clone, Copy, Debug)]
pub struct NcHypergeomWallenius {
    /// The population size.
    pub big_m: f64,
    /// The number of type-I objects.
    pub n: f64,
    /// The number of draws.
    pub big_n: f64,
    /// The odds ratio.
    pub odds: f64,
}

impl NcHypergeomWallenius {
    fn bounds(&self) -> (f64, f64) {
        (
            (self.big_n - (self.big_m - self.n)).max(0.0),
            self.n.min(self.big_n),
        )
    }

    /// The mass at `k`: `C(n, k) C(M - n, N - k) int_0^1 (1 - t^(w/D))^k (1 - t^(1/D))^(N - k) dt` with
    /// `D = w (n - k) + (M - n) - (N - k)`.
    fn mass(&self, k: f64) -> f64 {
        let (lo, hi) = self.bounds();
        if k < lo || k > hi {
            return 0.0;
        }
        let (m, n, nn, w) = (self.big_m, self.n, self.big_n, self.odds);
        let d = w * (n - k) + (m - n) - (nn - k);
        if d <= 0.0 {
            return 1.0;
        }
        let lnc =
            |a: f64, b: f64| sp::gammaln(a + 1.0) - sp::gammaln(b + 1.0) - sp::gammaln(a - b + 1.0);
        // t = u^D removes the singular slope of t^(1/D) at 0
        let f = |u: f64| {
            let a = (1.0 - u.powf(w)).max(0.0).powf(k);
            let b = (1.0 - u).max(0.0).powf(nn - k);
            d * u.powf(d - 1.0) * a * b
        };
        let integral = quad_with(f, 0.0, 1.0, 1e-15, 1e-13, 400).value;
        let p = (lnc(n, k) + lnc(m - n, nn - k)).exp() * integral;
        // SciPy's quadrature has an absolute tolerance and returns 0 for masses this small
        if p < 1e-30 { 0.0 } else { p }
    }

    fn masses(&self) -> Vec<f64> {
        let (lo, hi) = self.bounds();
        (lo as i64..=hi as i64)
            .map(|k| self.mass(k as f64))
            .collect()
    }
}

impl DiscreteDist for NcHypergeomWallenius {
    fn args_ok(&self) -> bool {
        let (m, n, nn) = (self.big_m, self.n, self.big_n);
        self.odds > 0.0 && m >= 0.0 && n >= 0.0 && n <= m && nn >= 0.0 && nn <= m
    }
    fn support(&self) -> (f64, f64) {
        self.bounds()
    }
    fn pmf0(&self, k: f64) -> f64 {
        self.mass(k)
    }
    fn cdf0(&self, k: f64) -> f64 {
        let (lo, hi) = self.bounds();
        if k < lo {
            return 0.0;
        }
        let m = self.masses();
        m[..((k.min(hi) - lo) as usize) + 1]
            .iter()
            .sum::<f64>()
            .min(1.0)
    }
    fn sf0(&self, k: f64) -> f64 {
        let (lo, hi) = self.bounds();
        if k < lo {
            return 1.0;
        }
        if k >= hi {
            return 0.0;
        }
        self.masses()[((k - lo) as usize) + 1..]
            .iter()
            .sum::<f64>()
            .min(1.0)
    }
    fn stats0(&self) -> (f64, f64, f64, f64) {
        let (lo, _) = self.bounds();
        let mut raw = [0.0; 4];
        for (i, p) in self.masses().iter().enumerate() {
            let k = lo + i as f64;
            for (j, r) in raw.iter_mut().enumerate() {
                *r += p * k.powi(j as i32 + 1);
            }
        }
        super::discrete::from_raw(raw[0], raw[1], raw[2], raw[3])
    }
}

/// How the odds ratio is estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OddsKind {
    /// The conditional maximum likelihood estimate.
    Conditional,
    /// The sample (cross-product) estimate.
    Sample,
}

/// The result of [`odds_ratio`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OddsRatio {
    /// The estimate.
    pub statistic: f64,
    table: [[f64; 2]; 2],
    kind: OddsKind,
}

/// `[lo, hi]` bracketing the root of a monotone `func` of the non-centrality, starting from 1 and scaling by two.
fn solve_nc(func: impl Fn(f64) -> f64) -> f64 {
    let mut nc = 1.0;
    let value = func(nc);
    if value == 0.0 {
        return nc;
    }
    let (lo, hi);
    if value > 0.0 {
        nc /= 2.0;
        while func(nc) > 0.0 {
            nc /= 2.0;
        }
        lo = nc;
        hi = 2.0 * nc;
    } else {
        nc *= 2.0;
        while func(nc) < 0.0 {
            nc *= 2.0;
        }
        lo = nc / 2.0;
        hi = nc;
    }
    brentq(&func, lo, hi, 1e-13, 8.881_784_197_001_252e-16, 300).map_or(f64::NAN, |r| r.root)
}

fn hyper_params(table: &[[f64; 2]; 2]) -> (f64, f64, f64, f64) {
    let x = table[0][0];
    let m = table[0][0] + table[0][1] + table[1][0] + table[1][1];
    let n = table[0][0] + table[0][1];
    let big_n = table[0][0] + table[1][0];
    (x, m, n, big_n)
}

fn sample_odds(table: &[[f64; 2]; 2]) -> f64 {
    if table[1][0] > 0.0 && table[0][1] > 0.0 {
        table[0][0] * table[1][1] / (table[1][0] * table[0][1])
    } else if table[0][0] == 0.0 || table[1][1] == 0.0 {
        f64::NAN
    } else {
        f64::INFINITY
    }
}

/// `scipy.stats.contingency.odds_ratio(table, kind)` for a 2x2 table of counts.
///
/// # Errors
/// `ValueError` for a negative entry.
pub fn odds_ratio(table: [[f64; 2]; 2], kind: OddsKind) -> Result<OddsRatio> {
    if table.iter().flatten().any(|&v| v < 0.0 || v != v.floor()) {
        return Err(value_error(
            "All values in `table` must be nonnegative integers.",
        ));
    }
    let degenerate = (table[0][0] + table[0][1] == 0.0)
        || (table[1][0] + table[1][1] == 0.0)
        || (table[0][0] + table[1][0] == 0.0)
        || (table[0][1] + table[1][1] == 0.0);
    let statistic = if degenerate {
        f64::NAN
    } else if kind == OddsKind::Sample {
        sample_odds(&table)
    } else {
        let (x, m, n, big_n) = hyper_params(&table);
        let d = NcHypergeomFisher {
            big_m: m,
            n,
            big_n,
            odds: 1.0,
        };
        let (lo, hi) = d.support();
        if x == lo {
            0.0
        } else if x == hi {
            f64::INFINITY
        } else {
            solve_nc(|nc| {
                NcHypergeomFisher {
                    big_m: m,
                    n,
                    big_n,
                    odds: nc,
                }
                .mean()
                    - x
            })
        }
    };
    Ok(OddsRatio {
        statistic,
        table,
        kind,
    })
}

impl OddsRatio {
    /// The confidence interval `(low, high)` of the odds ratio.
    ///
    /// # Errors
    /// `ValueError` unless `confidence_level` is in `[0, 1]`.
    pub fn confidence_interval(
        &self,
        confidence_level: f64,
        alternative: Alternative,
    ) -> Result<(f64, f64)> {
        if !(0.0..=1.0).contains(&confidence_level) {
            return Err(value_error("confidence_level must be between 0 and 1"));
        }
        let t = &self.table;
        let zero_margin = (t[0][0] + t[0][1] == 0.0)
            || (t[1][0] + t[1][1] == 0.0)
            || (t[0][0] + t[1][0] == 0.0)
            || (t[0][1] + t[1][1] == 0.0);
        if zero_margin {
            return Ok((0.0, f64::INFINITY));
        }
        if self.kind == OddsKind::Sample {
            let or = sample_odds(t);
            let log_or = or.ln();
            let se = t.iter().flatten().map(|v| 1.0 / v).sum::<f64>().sqrt();
            let (lo, hi) = match alternative {
                Alternative::Less => (f64::NEG_INFINITY, log_or + sp::ndtri(confidence_level) * se),
                Alternative::Greater => (log_or - sp::ndtri(confidence_level) * se, f64::INFINITY),
                Alternative::TwoSided => {
                    let z = sp::ndtri(0.5 * confidence_level + 0.5);
                    (log_or - z * se, log_or + z * se)
                }
            };
            return Ok((lo.exp(), hi.exp()));
        }
        let (x, m, n, big_n) = hyper_params(t);
        let dist = |nc: f64| NcHypergeomFisher {
            big_m: m,
            n,
            big_n,
            odds: nc,
        };
        let sample = sample_odds(t);
        let upper = |alpha: f64| {
            if sample == f64::INFINITY {
                f64::INFINITY
            } else {
                solve_nc(|nc| -dist(nc).cdf0(x) + alpha)
            }
        };
        let lower = |alpha: f64| {
            if sample == 0.0 {
                0.0
            } else {
                solve_nc(|nc| dist(nc).sf0(x - 1.0) - alpha)
            }
        };
        Ok(match alternative {
            Alternative::TwoSided => {
                let alpha = 0.5 * (1.0 - confidence_level);
                (lower(alpha), upper(alpha))
            }
            Alternative::Less => (0.0, upper(1.0 - confidence_level)),
            Alternative::Greater => (lower(1.0 - confidence_level), f64::INFINITY),
        })
    }
}
