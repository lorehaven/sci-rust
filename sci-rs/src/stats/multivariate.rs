//! The multivariate distributions of `scipy.stats`: `dirichlet`, `multinomial`, `dirichlet_multinomial`, `multivariate_normal`
//! and `multivariate_t` (density and moment methods; sampling is not provided).

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use std::f64::consts::PI;

use super::discrete::{Binom, FrozenDiscrete};
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `x ln y`, with `0 ln 0 = 0`.
fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 && !y.is_nan() {
        0.0
    } else {
        x * y.ln()
    }
}

/// `scipy.stats.dirichlet(alpha)`.
#[derive(Clone, Debug)]
pub struct Dirichlet {
    alpha: Vec<f64>,
}

impl Dirichlet {
    /// The distribution with concentration `alpha`.
    ///
    /// # Errors
    /// `ValueError` unless there are at least two parameters, all positive.
    pub fn new(alpha: &[f64]) -> Result<Self> {
        if alpha.len() < 2 {
            return Err(value_error("`alpha` must have at least two entries."));
        }
        if alpha.iter().any(|&a| a <= 0.0 || a.is_nan()) {
            return Err(value_error("All parameters must be greater than 0"));
        }
        Ok(Self {
            alpha: alpha.to_vec(),
        })
    }

    fn check(&self, x: &[f64]) -> Result<Vec<f64>> {
        let k = self.alpha.len();
        let mut x = x.to_vec();
        if x.len() == k - 1 {
            let last = 1.0 - x.iter().sum::<f64>();
            x.push(last);
        }
        if x.len() != k {
            return Err(value_error(
                "Vector 'x' must have either the same number of entries as, or one entry fewer than, parameter vector 'a'.",
            ));
        }
        if x.iter().any(|&v| v < 0.0) {
            return Err(value_error(
                "Each entry in 'x' must be greater than or equal to zero.",
            ));
        }
        if x.iter().any(|&v| v > 1.0) {
            return Err(value_error(
                "Each entry in 'x' must be smaller or equal one.",
            ));
        }
        if (x.iter().sum::<f64>() - 1.0).abs() > 1e-9 {
            return Err(value_error(
                "The input vector 'x' must lie within the normal simplex.",
            ));
        }
        Ok(x)
    }

    /// The log of the density at `x`.
    ///
    /// # Errors
    /// `ValueError` unless `x` lies on the simplex.
    pub fn logpdf(&self, x: &[f64]) -> Result<f64> {
        let x = self.check(x)?;
        let a0: f64 = self.alpha.iter().sum();
        let lnb: f64 = self.alpha.iter().map(|&a| sp::gammaln(a)).sum::<f64>() - sp::gammaln(a0);
        Ok(self
            .alpha
            .iter()
            .zip(&x)
            .map(|(&a, &v)| xlogy(a - 1.0, v))
            .sum::<f64>()
            - lnb)
    }

    /// The density at `x`.
    ///
    /// # Errors
    /// As [`Dirichlet::logpdf`].
    pub fn pdf(&self, x: &[f64]) -> Result<f64> {
        Ok(self.logpdf(x)?.exp())
    }

    /// The mean.
    #[must_use]
    pub fn mean(&self) -> Vec<f64> {
        let a0: f64 = self.alpha.iter().sum();
        self.alpha.iter().map(|a| a / a0).collect()
    }

    /// The variances.
    #[must_use]
    pub fn var(&self) -> Vec<f64> {
        let a0: f64 = self.alpha.iter().sum();
        self.alpha
            .iter()
            .map(|a| a * (a0 - a) / (a0 * a0 * (a0 + 1.0)))
            .collect()
    }

    /// The covariance matrix.
    #[must_use]
    pub fn cov(&self) -> Vec<Vec<f64>> {
        let a0: f64 = self.alpha.iter().sum();
        let d = a0 * a0 * (a0 + 1.0);
        let k = self.alpha.len();
        let mut c = vec![vec![0.0; k]; k];
        for i in 0..k {
            for j in 0..k {
                c[i][j] = if i == j {
                    self.alpha[i] * (a0 - self.alpha[i]) / d
                } else {
                    -self.alpha[i] * self.alpha[j] / d
                };
            }
        }
        c
    }

    /// The differential entropy.
    #[must_use]
    pub fn entropy(&self) -> f64 {
        let a0: f64 = self.alpha.iter().sum();
        let k = self.alpha.len() as f64;
        let lnb: f64 = self.alpha.iter().map(|&a| sp::gammaln(a)).sum::<f64>() - sp::gammaln(a0);
        lnb + (a0 - k) * sp::digamma(a0)
            - self
                .alpha
                .iter()
                .map(|&a| (a - 1.0) * sp::digamma(a))
                .sum::<f64>()
    }
}

/// `scipy.stats.multinomial(n, p)`.
#[derive(Clone, Debug)]
pub struct Multinomial {
    n: u64,
    p: Vec<f64>,
}

impl Multinomial {
    /// `n` trials with cell probabilities `p` (normalised to sum to one when they are within a tolerance, like SciPy).
    ///
    /// # Errors
    /// `ValueError` for probabilities outside `[0, 1]` or not summing to one.
    pub fn new(n: u64, p: &[f64]) -> Result<Self> {
        if p.iter().any(|&v| !(0.0..=1.0).contains(&v)) {
            return Err(value_error(
                "each element of 'p' must be in the interval [0, 1]",
            ));
        }
        let s: f64 = p.iter().sum();
        if (s - 1.0).abs() > 1e-8 {
            return Err(value_error("sum(p) must be 1"));
        }
        Ok(Self { n, p: p.to_vec() })
    }

    /// The log of the probability mass at the counts `x`.
    ///
    /// # Errors
    /// `ValueError` for a wrong length.
    pub fn logpmf(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.p.len() {
            return Err(value_error("`x` and `p` must have the same length."));
        }
        let n = self.n as f64;
        if x.iter().any(|&v| v < 0.0 || v != v.floor()) || (x.iter().sum::<f64>() - n).abs() > 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(sp::gammaln(n + 1.0)
            + x.iter()
                .zip(&self.p)
                .map(|(&xi, &pi)| xlogy(xi, pi) - sp::gammaln(xi + 1.0))
                .sum::<f64>())
    }

    /// The probability mass at the counts `x`.
    ///
    /// # Errors
    /// As [`Multinomial::logpmf`].
    pub fn pmf(&self, x: &[f64]) -> Result<f64> {
        Ok(self.logpmf(x)?.exp())
    }

    /// The mean.
    #[must_use]
    pub fn mean(&self) -> Vec<f64> {
        self.p.iter().map(|p| self.n as f64 * p).collect()
    }

    /// The covariance matrix.
    #[must_use]
    pub fn cov(&self) -> Vec<Vec<f64>> {
        let n = self.n as f64;
        let k = self.p.len();
        let mut c = vec![vec![0.0; k]; k];
        for i in 0..k {
            for j in 0..k {
                c[i][j] = if i == j {
                    n * self.p[i] * (1.0 - self.p[i])
                } else {
                    -n * self.p[i] * self.p[j]
                };
            }
        }
        c
    }

    /// The entropy.
    #[must_use]
    pub fn entropy(&self) -> f64 {
        let n = self.n as f64;
        let entr: f64 = self.p.iter().map(|&p| -xlogy(p, p)).sum();
        let mut h = n * entr - sp::gammaln(n + 1.0);
        for &p in &self.p {
            let b = FrozenDiscrete::new(Binom { n, p }, 0.0);
            for x in 1..=self.n {
                let xf = x as f64;
                h += b.pmf(xf) * sp::gammaln(xf + 1.0);
            }
        }
        h
    }
}

/// `scipy.stats.dirichlet_multinomial(alpha, n)`.
#[derive(Clone, Debug)]
pub struct DirichletMultinomial {
    alpha: Vec<f64>,
    n: u64,
}

impl DirichletMultinomial {
    /// `n` trials with concentration `alpha`.
    ///
    /// # Errors
    /// `ValueError` unless `alpha` has positive entries.
    pub fn new(alpha: &[f64], n: u64) -> Result<Self> {
        if alpha.is_empty() || alpha.iter().any(|&a| a <= 0.0 || a.is_nan()) {
            return Err(value_error(
                "All parameters in `alpha` must be greater than 0.",
            ));
        }
        Ok(Self {
            alpha: alpha.to_vec(),
            n,
        })
    }

    /// The log of the probability mass at the counts `x`.
    ///
    /// # Errors
    /// `ValueError` for a wrong length.
    pub fn logpmf(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.alpha.len() {
            return Err(value_error("`x` and `alpha` must have the same length."));
        }
        let n = self.n as f64;
        if x.iter().any(|&v| v < 0.0 || v != v.floor()) || (x.iter().sum::<f64>() - n).abs() > 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        let a0: f64 = self.alpha.iter().sum();
        let mut lp = sp::gammaln(n + 1.0) + sp::gammaln(a0) - sp::gammaln(n + a0);
        for (&xi, &ai) in x.iter().zip(&self.alpha) {
            lp += sp::gammaln(xi + ai) - sp::gammaln(xi + 1.0) - sp::gammaln(ai);
        }
        Ok(lp)
    }

    /// The probability mass at the counts `x`.
    ///
    /// # Errors
    /// As [`DirichletMultinomial::logpmf`].
    pub fn pmf(&self, x: &[f64]) -> Result<f64> {
        Ok(self.logpmf(x)?.exp())
    }

    /// The mean.
    #[must_use]
    pub fn mean(&self) -> Vec<f64> {
        let a0: f64 = self.alpha.iter().sum();
        self.alpha.iter().map(|a| self.n as f64 * a / a0).collect()
    }

    /// The variances.
    #[must_use]
    pub fn var(&self) -> Vec<f64> {
        let a0: f64 = self.alpha.iter().sum();
        let n = self.n as f64;
        self.alpha
            .iter()
            .map(|a| n * a * (a0 - a) * (n + a0) / (a0 * a0 * (1.0 + a0)))
            .collect()
    }

    /// The covariance matrix.
    #[must_use]
    pub fn cov(&self) -> Vec<Vec<f64>> {
        let a0: f64 = self.alpha.iter().sum();
        let n = self.n as f64;
        let scale = n * (n + a0) / (a0 * a0 * (1.0 + a0));
        let k = self.alpha.len();
        let mut c = vec![vec![0.0; k]; k];
        for i in 0..k {
            for j in 0..k {
                let diag = if i == j { a0 * self.alpha[i] } else { 0.0 };
                c[i][j] = scale * (diag - self.alpha[i] * self.alpha[j]);
            }
        }
        c
    }
}

/// The lower Cholesky factor of a symmetric positive definite matrix.
fn cholesky(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = a[i][i] - s;
                if d <= 0.0 {
                    return Err(value_error("the input matrix must be positive definite"));
                }
                l[i][i] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - s) / l[j][j];
            }
        }
    }
    Ok(l)
}

/// The squared Mahalanobis distance `d' S^-1 d` through the Cholesky factor `l`, and `ln det S`.
fn mahalanobis(l: &[Vec<f64>], d: &[f64]) -> f64 {
    let n = d.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i][k] * y[k]).sum();
        y[i] = (d[i] - s) / l[i][i];
    }
    y.iter().map(|v| v * v).sum()
}

fn log_det(l: &[Vec<f64>]) -> f64 {
    2.0 * l.iter().enumerate().map(|(i, r)| r[i].ln()).sum::<f64>()
}

fn check_square(loc: &[f64], cov: &[Vec<f64>]) -> Result<()> {
    if cov.len() != loc.len() || cov.iter().any(|r| r.len() != loc.len()) {
        return Err(value_error(
            "Array 'mean' must be a vector of length matching the covariance matrix.",
        ));
    }
    Ok(())
}

/// `scipy.stats.multivariate_normal(mean, cov)` (non-singular covariance).
#[derive(Clone, Debug)]
pub struct MultivariateNormal {
    mean: Vec<f64>,
    chol: Vec<Vec<f64>>,
}

impl MultivariateNormal {
    /// The distribution with the given mean and covariance.
    ///
    /// # Errors
    /// `ValueError` for mismatched shapes or a covariance that is not positive definite.
    pub fn new(mean: &[f64], cov: &[Vec<f64>]) -> Result<Self> {
        check_square(mean, cov)?;
        Ok(Self {
            mean: mean.to_vec(),
            chol: cholesky(cov)?,
        })
    }

    /// The log of the density at `x`.
    ///
    /// # Errors
    /// `ValueError` for a point of the wrong dimension.
    pub fn logpdf(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.mean.len() {
            return Err(value_error("`x` has the wrong dimension."));
        }
        let d: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        let k = self.mean.len() as f64;
        Ok(-0.5 * (k * (2.0 * PI).ln() + log_det(&self.chol) + mahalanobis(&self.chol, &d)))
    }

    /// The density at `x`.
    ///
    /// # Errors
    /// As [`MultivariateNormal::logpdf`].
    pub fn pdf(&self, x: &[f64]) -> Result<f64> {
        Ok(self.logpdf(x)?.exp())
    }

    /// The differential entropy.
    #[must_use]
    pub fn entropy(&self) -> f64 {
        let k = self.mean.len() as f64;
        0.5 * (k * (1.0 + (2.0 * PI).ln()) + log_det(&self.chol))
    }
}

/// `scipy.stats.multivariate_t(loc, shape, df)`.
#[derive(Clone, Debug)]
pub struct MultivariateT {
    loc: Vec<f64>,
    chol: Vec<Vec<f64>>,
    df: f64,
}

impl MultivariateT {
    /// The distribution with location `loc`, scale matrix `shape` and `df` degrees of freedom.
    ///
    /// # Errors
    /// `ValueError` for mismatched shapes, a shape that is not positive definite, or `df <= 0`.
    pub fn new(loc: &[f64], shape: &[Vec<f64>], df: f64) -> Result<Self> {
        check_square(loc, shape)?;
        if df <= 0.0 {
            return Err(value_error("Degrees of freedom must be greater than 0."));
        }
        Ok(Self {
            loc: loc.to_vec(),
            chol: cholesky(shape)?,
            df,
        })
    }

    /// The log of the density at `x`.
    ///
    /// # Errors
    /// `ValueError` for a point of the wrong dimension.
    pub fn logpdf(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.loc.len() {
            return Err(value_error("`x` has the wrong dimension."));
        }
        let d: Vec<f64> = x.iter().zip(&self.loc).map(|(a, b)| a - b).collect();
        let (dim, df) = (self.loc.len() as f64, self.df);
        let maha = mahalanobis(&self.chol, &d);
        Ok(sp::gammaln(0.5 * (df + dim))
            - sp::gammaln(0.5 * df)
            - 0.5 * dim * (df * PI).ln()
            - 0.5 * log_det(&self.chol)
            - 0.5 * (df + dim) * (maha / df).ln_1p())
    }

    /// The density at `x`.
    ///
    /// # Errors
    /// As [`MultivariateT::logpdf`].
    pub fn pdf(&self, x: &[f64]) -> Result<f64> {
        Ok(self.logpdf(x)?.exp())
    }
}
