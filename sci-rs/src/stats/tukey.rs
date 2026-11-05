//! `scipy.stats.studentized_range` and `tukey_hsd`.

use std::f64::consts::PI;

use crate::integrate::quad_with;
use crate::optimize::brentq;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The studentized range distribution with `k` groups and `df` degrees of freedom (`scipy.stats.studentized_range`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudentizedRange {
    /// The number of groups (greater than one).
    pub k: f64,
    /// The degrees of freedom (greater than one).
    pub df: f64,
}

fn phi(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

/// `int phi(z) [Phi(z+w) - Phi(z)]^(k-1) dz` times `k`: the CDF of the range of `k` standard normals at `w`.
fn range_cdf(w: f64, k: f64) -> f64 {
    if w <= 0.0 {
        return 0.0;
    }
    let f = |z: f64| phi(z) * (sp::ndtr(z + w) - sp::ndtr(z)).max(0.0).powf(k - 1.0);
    let mid = -0.5 * w;
    let v = quad_with(f, -10.0, mid, 1e-12, 1e-12, 100).value
        + quad_with(f, mid, 10.0, 1e-12, 1e-12, 100).value;
    (k * v).min(1.0)
}

/// Derivative of [`range_cdf`] in `w`.
fn range_pdf(w: f64, k: f64) -> f64 {
    if w <= 0.0 {
        return 0.0;
    }
    let f = |z: f64| phi(z) * phi(z + w) * (sp::ndtr(z + w) - sp::ndtr(z)).max(0.0).powf(k - 2.0);
    let mid = -0.5 * w;
    k * (k - 1.0)
        * (quad_with(f, -10.0, mid, 1e-12, 1e-12, 100).value
            + quad_with(f, mid, 10.0, 1e-12, 1e-12, 100).value)
}

impl StudentizedRange {
    /// The distribution for `k` groups and `df` degrees of freedom.
    ///
    /// # Errors
    /// `ValueError` unless both parameters exceed one.
    pub fn new(k: f64, df: f64) -> Result<Self> {
        if !(k > 1.0 && df > 1.0) {
            return Err(value_error("`k` and `df` must be greater than one"));
        }
        Ok(Self { k, df })
    }

    /// The density of `s = sqrt(chi2_df / df)`.
    fn s_pdf(&self, s: f64) -> f64 {
        let v = self.df;
        (v / 2.0 * v.ln() + (v - 1.0) * s.ln()
            - v * s * s / 2.0
            - (v / 2.0 - 1.0) * std::f64::consts::LN_2
            - sp::gammaln(v / 2.0))
        .exp()
    }

    fn integrate_s(&self, g: impl Fn(f64) -> f64) -> f64 {
        let top = 1.0 + 10.0 / self.df.sqrt() + 2.0;
        let h = |s: f64| self.s_pdf(s) * g(s);
        quad_with(h, 0.0, 1.0, 1e-11, 1e-11, 100).value
            + quad_with(h, 1.0, top, 1e-11, 1e-11, 100).value
    }

    /// The probability density at `x`.
    #[must_use]
    pub fn pdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        self.integrate_s(|s| s * range_pdf(x * s, self.k))
    }

    /// The cumulative distribution function at `x`.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        self.integrate_s(|s| range_cdf(x * s, self.k))
            .clamp(0.0, 1.0)
    }

    /// The survival function at `x`.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        1.0 - self.cdf(x)
    }

    /// The quantile function at probability `p`.
    ///
    /// # Errors
    /// `ValueError` for `p` outside `[0, 1]`.
    pub fn ppf(&self, p: f64) -> Result<f64> {
        if !(0.0..=1.0).contains(&p) {
            return Err(value_error("probability must lie in [0, 1]"));
        }
        if p == 0.0 {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        let mut hi = 4.0;
        while self.cdf(hi) < p {
            hi *= 2.0;
            if hi > 1e4 {
                return Ok(f64::INFINITY);
            }
        }
        brentq(|x| self.cdf(x) - p, 0.0, hi, 1e-12, 1e-12, 200)
            .map(|r| r.root)
            .map_err(|_| value_error("ppf did not converge"))
    }
}

/// The `(low, high)` bounds of confidence intervals, indexed `[i][j]` like the statistic.
pub type Intervals = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// The result of [`tukey_hsd`]: matrices indexed `[i][j]` for group `i` against group `j`.
#[derive(Clone, Debug, PartialEq)]
pub struct TukeyHsd {
    /// `mean_i - mean_j`.
    pub statistic: Vec<Vec<f64>>,
    /// The p-values.
    pub pvalue: Vec<Vec<f64>>,
    std_err: Vec<Vec<f64>>,
    k: usize,
    df: f64,
}

impl TukeyHsd {
    /// The simultaneous confidence intervals `(low, high)` of the mean differences at confidence level `1 - alpha`.
    ///
    /// # Errors
    /// `ValueError` for `alpha` outside `(0, 1)`.
    pub fn confidence_interval(&self, confidence_level: f64) -> Result<Intervals> {
        let dist = StudentizedRange::new(self.k as f64, self.df)?;
        let q = dist.ppf(confidence_level)?;
        let mut low = self.statistic.clone();
        let mut high = self.statistic.clone();
        for i in 0..self.k {
            for j in 0..self.k {
                let w = q * self.std_err[i][j];
                low[i][j] = self.statistic[i][j] - w;
                high[i][j] = self.statistic[i][j] + w;
            }
        }
        Ok((low, high))
    }
}

/// `scipy.stats.tukey_hsd(*args)`: Tukey's honestly significant difference test for equal means of several groups.
///
/// # Errors
/// `ValueError` for fewer than two groups, a group with fewer than two values, or no residual degrees of freedom.
pub fn tukey_hsd(groups: &[&[f64]]) -> Result<TukeyHsd> {
    let k = groups.len();
    if k < 2 {
        return Err(value_error("there must be at least two groups"));
    }
    if groups.iter().any(|g| g.len() < 2) {
        return Err(value_error("each group must contain at least two values"));
    }
    let n: Vec<f64> = groups.iter().map(|g| g.len() as f64).collect();
    let total: f64 = n.iter().sum();
    let df = total - k as f64;
    if df < 1.0 {
        return Err(value_error("not enough observations"));
    }
    let means: Vec<f64> = groups
        .iter()
        .map(|g| g.iter().sum::<f64>() / g.len() as f64)
        .collect();
    let sse: f64 = groups
        .iter()
        .zip(&means)
        .map(|(g, m)| g.iter().map(|x| (x - m).powi(2)).sum::<f64>())
        .sum();
    let mse = sse / df;
    let dist = StudentizedRange::new(k as f64, df)?;
    let mut statistic = vec![vec![0.0; k]; k];
    let mut pvalue = vec![vec![1.0; k]; k];
    let mut std_err = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            statistic[i][j] = means[i] - means[j];
            let se = (0.5 * (1.0 / n[i] + 1.0 / n[j]) * mse).sqrt();
            std_err[i][j] = se;
            if i != j {
                pvalue[i][j] = dist.sf(statistic[i][j].abs() / se);
            }
        }
    }
    Ok(TukeyHsd {
        statistic,
        pvalue,
        std_err,
        k,
        df,
    })
}
