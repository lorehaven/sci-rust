//! The matrix-variate and other multivariate distributions of `scipy.stats`: `wishart`, `invwishart`, `matrix_normal`, `matrix_t`,
//! `multivariate_hypergeom` and `normal_inverse_gamma` (density, moments and entropy; sampling is not provided).

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use std::f64::consts::{LN_2, PI};

use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

type Mat = Vec<Vec<f64>>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn square(a: &Mat) -> Result<usize> {
    let n = a.len();
    if n == 0 || a.iter().any(|r| r.len() != n) {
        return Err(value_error("expected a non-empty square matrix"));
    }
    Ok(n)
}

pub(super) fn cholesky(a: &Mat) -> Result<Mat> {
    let n = square(a)?;
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = a[i][i] - s;
                if d <= 0.0 {
                    return Err(value_error("the matrix must be positive definite"));
                }
                l[i][i] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - s) / l[j][j];
            }
        }
    }
    Ok(l)
}

pub(super) fn logdet(a: &Mat) -> Result<f64> {
    let l = cholesky(a)?;
    Ok(2.0 * l.iter().enumerate().map(|(i, r)| r[i].ln()).sum::<f64>())
}

/// The inverse of a symmetric positive definite matrix.
pub(super) fn inverse(a: &Mat) -> Result<Mat> {
    let n = square(a)?;
    let l = cholesky(a)?;
    let mut inv = vec![vec![0.0; n]; n];
    for c in 0..n {
        // solve L y = e_c, then L^T x = y
        let mut y = vec![0.0; n];
        for i in 0..n {
            let s: f64 = (0..i).map(|k| l[i][k] * y[k]).sum();
            y[i] = (if i == c { 1.0 } else { 0.0 } - s) / l[i][i];
        }
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|k| l[k][i] * inv[k][c]).sum();
            inv[i][c] = (y[i] - s) / l[i][i];
        }
    }
    Ok(inv)
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    (0..a.len())
        .map(|i| {
            (0..b[0].len())
                .map(|j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}

fn trace(a: &Mat) -> f64 {
    (0..a.len()).map(|i| a[i][i]).sum()
}

fn transpose(a: &Mat) -> Mat {
    (0..a[0].len())
        .map(|j| a.iter().map(|r| r[j]).collect())
        .collect()
}

fn sub(a: &Mat, b: &Mat) -> Mat {
    a.iter()
        .zip(b)
        .map(|(r, s)| r.iter().zip(s).map(|(x, y)| x - y).collect())
        .collect()
}

/// `scipy.stats.wishart(df, scale)`.
#[derive(Clone, Debug)]
pub struct Wishart {
    df: f64,
    scale: Mat,
    dim: usize,
    log_det_scale: f64,
    scale_inv: Mat,
}

impl Wishart {
    /// The Wishart distribution with `df` degrees of freedom and scale matrix `scale`.
    ///
    /// # Errors
    /// `ValueError` unless `scale` is symmetric positive definite and `df >= dim`.
    pub fn new(df: f64, scale: &Mat) -> Result<Self> {
        let dim = square(scale)?;
        if df < dim as f64 {
            return Err(value_error(
                "Degrees of freedom must be at least the dimension",
            ));
        }
        Ok(Self {
            df,
            scale: scale.clone(),
            dim,
            log_det_scale: logdet(scale)?,
            scale_inv: inverse(scale)?,
        })
    }

    /// The log of the density at the positive definite `x`.
    ///
    /// # Errors
    /// `ValueError` unless `x` is positive definite of the right size.
    pub fn logpdf(&self, x: &Mat) -> Result<f64> {
        if square(x)? != self.dim {
            return Err(value_error("x has the wrong dimension"));
        }
        let d = self.dim as f64;
        let tr = trace(&matmul(&self.scale_inv, x));
        Ok(0.5 * (self.df - d - 1.0) * logdet(x)?
            - 0.5 * tr
            - 0.5 * self.df * d * LN_2
            - 0.5 * self.df * self.log_det_scale
            - sp::multigammaln(0.5 * self.df, self.dim as u32)?)
    }

    /// The density at `x`.
    ///
    /// # Errors
    /// As [`Wishart::logpdf`].
    pub fn pdf(&self, x: &Mat) -> Result<f64> {
        Ok(self.logpdf(x)?.exp())
    }

    /// The mean `df * scale`.
    #[must_use]
    pub fn mean(&self) -> Mat {
        self.scale
            .iter()
            .map(|r| r.iter().map(|v| v * self.df).collect())
            .collect()
    }

    /// The mode `(df - dim - 1) * scale` (when `df >= dim + 1`).
    #[must_use]
    pub fn mode(&self) -> Option<Mat> {
        (self.df >= self.dim as f64 + 1.0).then(|| {
            self.scale
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|v| v * (self.df - self.dim as f64 - 1.0))
                        .collect()
                })
                .collect()
        })
    }

    /// The elementwise variance.
    #[must_use]
    pub fn var(&self) -> Mat {
        (0..self.dim)
            .map(|i| {
                (0..self.dim)
                    .map(|j| {
                        self.df * (self.scale[i][j].powi(2) + self.scale[i][i] * self.scale[j][j])
                    })
                    .collect()
            })
            .collect()
    }

    /// The differential entropy.
    ///
    /// # Errors
    /// None for a valid distribution.
    pub fn entropy(&self) -> Result<f64> {
        let d = self.dim as f64;
        let psi: f64 = (1..=self.dim)
            .map(|i| sp::digamma(0.5 * (self.df - d + i as f64)))
            .sum();
        Ok(0.5 * (d + 1.0) * self.log_det_scale
            + 0.5 * d * (d + 1.0) * LN_2
            + sp::multigammaln(0.5 * self.df, self.dim as u32)?
            - 0.5 * (self.df - d - 1.0) * psi
            + 0.5 * self.df * d)
    }
}

/// `scipy.stats.invwishart(df, scale)`.
#[derive(Clone, Debug)]
pub struct InvWishart {
    df: f64,
    scale: Mat,
    dim: usize,
    log_det_scale: f64,
}

impl InvWishart {
    /// The inverse Wishart distribution.
    ///
    /// # Errors
    /// `ValueError` unless `scale` is symmetric positive definite and `df >= dim`.
    pub fn new(df: f64, scale: &Mat) -> Result<Self> {
        let dim = square(scale)?;
        if df < dim as f64 {
            return Err(value_error(
                "Degrees of freedom must be at least the dimension",
            ));
        }
        Ok(Self {
            df,
            scale: scale.clone(),
            dim,
            log_det_scale: logdet(scale)?,
        })
    }

    /// The log of the density at the positive definite `x`.
    ///
    /// # Errors
    /// `ValueError` unless `x` is positive definite of the right size.
    pub fn logpdf(&self, x: &Mat) -> Result<f64> {
        if square(x)? != self.dim {
            return Err(value_error("x has the wrong dimension"));
        }
        let d = self.dim as f64;
        let tr = trace(&matmul(&self.scale, &inverse(x)?));
        Ok(0.5 * self.df * self.log_det_scale
            - 0.5 * self.df * d * LN_2
            - sp::multigammaln(0.5 * self.df, self.dim as u32)?
            - 0.5 * (self.df + d + 1.0) * logdet(x)?
            - 0.5 * tr)
    }

    /// The density at `x`.
    ///
    /// # Errors
    /// As [`InvWishart::logpdf`].
    pub fn pdf(&self, x: &Mat) -> Result<f64> {
        Ok(self.logpdf(x)?.exp())
    }

    /// The mean `scale / (df - dim - 1)` (when `df > dim + 1`).
    #[must_use]
    pub fn mean(&self) -> Option<Mat> {
        let d = self.dim as f64;
        (self.df > d + 1.0).then(|| {
            self.scale
                .iter()
                .map(|r| r.iter().map(|v| v / (self.df - d - 1.0)).collect())
                .collect()
        })
    }

    /// The mode `scale / (df + dim + 1)`.
    #[must_use]
    pub fn mode(&self) -> Mat {
        let d = self.dim as f64;
        self.scale
            .iter()
            .map(|r| r.iter().map(|v| v / (self.df + d + 1.0)).collect())
            .collect()
    }

    /// The elementwise variance (when `df > dim + 3`).
    #[must_use]
    pub fn var(&self) -> Option<Mat> {
        let (d, df) = (self.dim as f64, self.df);
        (df > d + 3.0).then(|| {
            let denom = (df - d) * (df - d - 1.0).powi(2) * (df - d - 3.0);
            (0..self.dim)
                .map(|i| {
                    (0..self.dim)
                        .map(|j| {
                            ((df - d + 1.0) * self.scale[i][j].powi(2)
                                + (df - d - 1.0) * self.scale[i][i] * self.scale[j][j])
                                / denom
                        })
                        .collect()
                })
                .collect()
        })
    }

    /// The differential entropy.
    ///
    /// # Errors
    /// None for a valid distribution.
    pub fn entropy(&self) -> Result<f64> {
        let (d, df) = (self.dim as f64, self.df);
        let psi: f64 = (1..=self.dim)
            .map(|i| sp::digamma(0.5 * (df - d + i as f64)))
            .sum();
        let e_logdet_x = self.log_det_scale - d * LN_2 - psi;
        let log_norm = 0.5 * df * self.log_det_scale
            - 0.5 * df * d * LN_2
            - sp::multigammaln(0.5 * df, self.dim as u32)?;
        // SciPy's value exceeds the exact expectation of -log pdf by (d^2 - 1) ln 2 / 2; it is reproduced as it is
        Ok(
            -(log_norm - 0.5 * (df + d + 1.0) * e_logdet_x - 0.5 * df * d)
                + 0.5 * (d * d - 1.0) * LN_2,
        )
    }
}

/// `scipy.stats.matrix_normal(mean, rowcov, colcov)`.
#[derive(Clone, Debug)]
pub struct MatrixNormal {
    mean: Mat,
    row_inv: Mat,
    col_inv: Mat,
    log_det_row: f64,
    log_det_col: f64,
}

impl MatrixNormal {
    /// The matrix normal distribution.
    ///
    /// # Errors
    /// `ValueError` for covariances that are not positive definite or do not match `mean`.
    pub fn new(mean: &Mat, rowcov: &Mat, colcov: &Mat) -> Result<Self> {
        let (n, m) = (mean.len(), mean.first().map_or(0, Vec::len));
        if square(rowcov)? != n || square(colcov)? != m {
            return Err(value_error(
                "the covariances must match the shape of the mean",
            ));
        }
        Ok(Self {
            mean: mean.clone(),
            row_inv: inverse(rowcov)?,
            col_inv: inverse(colcov)?,
            log_det_row: logdet(rowcov)?,
            log_det_col: logdet(colcov)?,
        })
    }

    /// The log of the density at `x`.
    ///
    /// # Errors
    /// `ValueError` for a matrix of the wrong shape.
    pub fn logpdf(&self, x: &Mat) -> Result<f64> {
        let (n, m) = (self.mean.len(), self.mean[0].len());
        if x.len() != n || x.iter().any(|r| r.len() != m) {
            return Err(value_error("x has the wrong shape"));
        }
        let dev = sub(x, &self.mean);
        let q = trace(&matmul(
            &self.col_inv,
            &matmul(&transpose(&dev), &matmul(&self.row_inv, &dev)),
        ));
        let (nf, mf) = (n as f64, m as f64);
        Ok(-0.5 * nf * mf * (2.0 * PI).ln()
            - 0.5 * mf * self.log_det_row
            - 0.5 * nf * self.log_det_col
            - 0.5 * q)
    }

    /// The density at `x`.
    ///
    /// # Errors
    /// As [`MatrixNormal::logpdf`].
    pub fn pdf(&self, x: &Mat) -> Result<f64> {
        Ok(self.logpdf(x)?.exp())
    }

    /// The differential entropy.
    #[must_use]
    pub fn entropy(&self) -> f64 {
        let (nf, mf) = (self.mean.len() as f64, self.mean[0].len() as f64);
        0.5 * nf * mf * (1.0 + (2.0 * PI).ln())
            + 0.5 * mf * self.log_det_row
            + 0.5 * nf * self.log_det_col
    }
}

/// `scipy.stats.matrix_t(mean, row_spread, col_spread, df)`.
#[derive(Clone, Debug)]
pub struct MatrixT {
    mean: Mat,
    row_spread: Mat,
    col_inv: Mat,
    log_det_row: f64,
    log_det_col: f64,
    df: f64,
}

impl MatrixT {
    /// The matrix variate t distribution.
    ///
    /// # Errors
    /// `ValueError` for spreads that are not positive definite or do not match `mean`, or `df <= 0`.
    pub fn new(mean: &Mat, row_spread: &Mat, col_spread: &Mat, df: f64) -> Result<Self> {
        let (n, m) = (mean.len(), mean.first().map_or(0, Vec::len));
        if square(row_spread)? != n || square(col_spread)? != m || df <= 0.0 {
            return Err(value_error(
                "the spreads must match the shape of the mean and df must be positive",
            ));
        }
        Ok(Self {
            mean: mean.clone(),
            row_spread: row_spread.clone(),
            col_inv: inverse(col_spread)?,
            log_det_row: logdet(row_spread)?,
            log_det_col: logdet(col_spread)?,
            df,
        })
    }

    /// The log of the density at `x`.
    ///
    /// # Errors
    /// `ValueError` for a matrix of the wrong shape.
    pub fn logpdf(&self, x: &Mat) -> Result<f64> {
        let (n, m) = (self.mean.len(), self.mean[0].len());
        if x.len() != n || x.iter().any(|r| r.len() != m) {
            return Err(value_error("x has the wrong shape"));
        }
        let dev = sub(x, &self.mean);
        // I + Sigma^-1 (X - M) Omega^-1 (X - M)^T
        let inner = matmul(
            &inverse(&self.row_spread)?,
            &matmul(&dev, &matmul(&self.col_inv, &transpose(&dev))),
        );
        let mut a = inner;
        for i in 0..n {
            a[i][i] += 1.0;
        }
        // |I + K| through the LU determinant of a non-symmetric matrix
        let log_det_a = lu_logdet(&a)?;
        let (nf, mf, df) = (n as f64, m as f64, self.df);
        Ok(sp::multigammaln(0.5 * (df + nf + mf - 1.0), n as u32)?
            - sp::multigammaln(0.5 * (df + nf - 1.0), n as u32)?
            - 0.5 * nf * mf * PI.ln()
            - 0.5 * nf * self.log_det_col
            - 0.5 * mf * self.log_det_row
            - 0.5 * (df + nf + mf - 1.0) * log_det_a)
    }

    /// The density at `x`.
    ///
    /// # Errors
    /// As [`MatrixT::logpdf`].
    pub fn pdf(&self, x: &Mat) -> Result<f64> {
        Ok(self.logpdf(x)?.exp())
    }
}

/// `ln |det A|` of a square matrix with positive determinant, by Gaussian elimination with partial pivoting.
fn lu_logdet(a: &Mat) -> Result<f64> {
    let n = square(a)?;
    let mut m = a.clone();
    let mut total = 0.0;
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))
            .unwrap_or(c);
        if m[p][c] == 0.0 {
            return Err(value_error("singular matrix"));
        }
        m.swap(c, p);
        total += m[c][c].abs().ln();
        for i in c + 1..n {
            let f = m[i][c] / m[c][c];
            for j in c..n {
                m[i][j] -= f * m[c][j];
            }
        }
    }
    Ok(total)
}

/// `scipy.stats.multivariate_hypergeom(m, n)`.
#[derive(Clone, Debug)]
pub struct MultivariateHypergeom {
    m: Vec<f64>,
    n: f64,
}

impl MultivariateHypergeom {
    /// `n` draws without replacement from a population with `m[i]` objects of colour `i`.
    ///
    /// # Errors
    /// `ValueError` for negative counts or `n` above the population.
    pub fn new(m: &[f64], n: f64) -> Result<Self> {
        if m.iter().any(|v| *v < 0.0 || *v != v.floor())
            || n < 0.0
            || n != n.floor()
            || n > m.iter().sum::<f64>()
        {
            return Err(value_error("invalid population or sample size"));
        }
        Ok(Self { m: m.to_vec(), n })
    }

    /// The log of the probability mass of the counts `x`.
    ///
    /// # Errors
    /// `ValueError` for a vector of the wrong length.
    pub fn logpmf(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.m.len() {
            return Err(value_error("x has the wrong length"));
        }
        if x.iter().any(|v| *v < 0.0 || *v != v.floor())
            || (x.iter().sum::<f64>() - self.n).abs() > 0.0
            || x.iter().zip(&self.m).any(|(a, b)| a > b)
        {
            return Ok(f64::NEG_INFINITY);
        }
        let lnc =
            |a: f64, b: f64| sp::gammaln(a + 1.0) - sp::gammaln(b + 1.0) - sp::gammaln(a - b + 1.0);
        let total: f64 = self.m.iter().sum();
        Ok(x.iter()
            .zip(&self.m)
            .map(|(xi, mi)| lnc(*mi, *xi))
            .sum::<f64>()
            - lnc(total, self.n))
    }

    /// The probability mass of the counts `x`.
    ///
    /// # Errors
    /// As [`MultivariateHypergeom::logpmf`].
    pub fn pmf(&self, x: &[f64]) -> Result<f64> {
        Ok(self.logpmf(x)?.exp())
    }

    /// The mean.
    #[must_use]
    pub fn mean(&self) -> Vec<f64> {
        let total: f64 = self.m.iter().sum();
        self.m.iter().map(|v| self.n * v / total).collect()
    }

    /// The variances.
    #[must_use]
    pub fn var(&self) -> Vec<f64> {
        let total: f64 = self.m.iter().sum();
        self.m
            .iter()
            .map(|v| self.n * (v / total) * (1.0 - v / total) * (total - self.n) / (total - 1.0))
            .collect()
    }

    /// The covariance matrix.
    #[must_use]
    pub fn cov(&self) -> Mat {
        let total: f64 = self.m.iter().sum();
        let f = (total - self.n) / (total - 1.0);
        (0..self.m.len())
            .map(|i| {
                (0..self.m.len())
                    .map(|j| {
                        if i == j {
                            self.n * (self.m[i] / total) * (1.0 - self.m[i] / total) * f
                        } else {
                            -self.n * self.m[i] * self.m[j] / (total * total) * f
                        }
                    })
                    .collect()
            })
            .collect()
    }
}

/// `scipy.stats.normal_inverse_gamma(mu, lmbda, a, b)`: the joint distribution of a normal mean and variance.
#[derive(Clone, Copy, Debug)]
pub struct NormalInverseGamma {
    /// The location.
    pub mu: f64,
    /// The precision multiplier (`lmbda > 0`).
    pub lmbda: f64,
    /// The inverse-gamma shape (`a > 0`).
    pub a: f64,
    /// The inverse-gamma scale (`b > 0`).
    pub b: f64,
}

impl NormalInverseGamma {
    /// The log of the density at `(x, s2)`.
    #[must_use]
    pub fn logpdf(&self, x: f64, s2: f64) -> f64 {
        if s2 <= 0.0 {
            return f64::NEG_INFINITY;
        }
        0.5 * self.lmbda.ln() - 0.5 * (2.0 * PI * s2).ln() + self.a * self.b.ln()
            - sp::gammaln(self.a)
            - (self.a + 1.0) * s2.ln()
            - (2.0 * self.b + self.lmbda * (x - self.mu).powi(2)) / (2.0 * s2)
    }

    /// The density at `(x, s2)`.
    #[must_use]
    pub fn pdf(&self, x: f64, s2: f64) -> f64 {
        self.logpdf(x, s2).exp()
    }

    /// The mean of `x` and of `s2`.
    #[must_use]
    pub fn mean(&self) -> (f64, f64) {
        (
            self.mu,
            if self.a > 1.0 {
                self.b / (self.a - 1.0)
            } else {
                f64::NAN
            },
        )
    }

    /// The variance of `x` and of `s2`.
    #[must_use]
    pub fn var(&self) -> (f64, f64) {
        (
            if self.a > 1.0 {
                self.b / (self.lmbda * (self.a - 1.0))
            } else {
                f64::NAN
            },
            if self.a > 2.0 {
                self.b * self.b / ((self.a - 1.0).powi(2) * (self.a - 2.0))
            } else {
                f64::NAN
            },
        )
    }
}
