//! `scipy.stats.gaussian_kde`: Gaussian kernel density estimation (evaluation, integration; resampling is not provided).

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use std::f64::consts::PI;

use super::dist::{Frozen, Norm};
use super::matrixdist::{inverse, logdet};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// How the bandwidth factor of [`GaussianKde`] is chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bandwidth {
    /// `neff^(-1 / (d + 4))`.
    Scott,
    /// `(neff (d + 2) / 4)^(-1 / (d + 4))`.
    Silverman,
    /// A fixed factor.
    Scalar(f64),
}

/// A Gaussian kernel density estimate of a `d`-dimensional data set.
#[derive(Clone, Debug)]
pub struct GaussianKde {
    dataset: Vec<Vec<f64>>,
    weights: Vec<f64>,
    d: usize,
    n: usize,
    neff: f64,
    factor: f64,
    covariance: Vec<Vec<f64>>,
    inv_cov: Vec<Vec<f64>>,
    log_det: f64,
}

impl GaussianKde {
    /// The estimate for `dataset` (`d` rows of `n` observations) with optional `weights`.
    ///
    /// # Errors
    /// `ValueError` for fewer than two points, ragged data, a singular covariance, or bad weights.
    pub fn new(dataset: &[Vec<f64>], weights: Option<&[f64]>, bw: Bandwidth) -> Result<Self> {
        let d = dataset.len();
        let n = dataset.first().map_or(0, Vec::len);
        if d == 0 || n < 2 || dataset.iter().any(|r| r.len() != n) {
            return Err(value_error(
                "`dataset` input should have multiple elements.",
            ));
        }
        let w: Vec<f64> = match weights {
            Some(w) => {
                if w.len() != n || w.iter().any(|v| *v < 0.0) {
                    return Err(value_error(
                        "`weights` input should be of length n and non-negative",
                    ));
                }
                let s: f64 = w.iter().sum();
                w.iter().map(|v| v / s).collect()
            }
            None => vec![1.0 / n as f64; n],
        };
        let neff = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
        let df = d as f64;
        let factor = match bw {
            Bandwidth::Scott => neff.powf(-1.0 / (df + 4.0)),
            Bandwidth::Silverman => (neff * (df + 2.0) / 4.0).powf(-1.0 / (df + 4.0)),
            Bandwidth::Scalar(f) => f,
        };
        let mean: Vec<f64> = dataset
            .iter()
            .map(|r| r.iter().zip(&w).map(|(x, wi)| x * wi).sum())
            .collect();
        let denom = 1.0 - w.iter().map(|v| v * v).sum::<f64>();
        let mut cov = vec![vec![0.0; d]; d];
        for i in 0..d {
            for j in 0..d {
                cov[i][j] = (0..n)
                    .map(|k| w[k] * (dataset[i][k] - mean[i]) * (dataset[j][k] - mean[j]))
                    .sum::<f64>()
                    / denom
                    * factor
                    * factor;
            }
        }
        let inv_cov = inverse(&cov)?;
        let log_det = logdet(&cov)?;
        Ok(Self {
            dataset: dataset.to_vec(),
            weights: w,
            d,
            n,
            neff,
            factor,
            covariance: cov,
            inv_cov,
            log_det,
        })
    }

    /// The dimension.
    #[must_use]
    pub fn d(&self) -> usize {
        self.d
    }

    /// The number of data points.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// The effective sample size.
    #[must_use]
    pub fn neff(&self) -> f64 {
        self.neff
    }

    /// The bandwidth factor.
    #[must_use]
    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// The kernel covariance (data covariance times `factor^2`).
    #[must_use]
    pub fn covariance(&self) -> &[Vec<f64>] {
        &self.covariance
    }

    /// The density at each of the points (`points[i]` the `i`-th coordinate of every point).
    ///
    /// # Errors
    /// `ValueError` for points of the wrong dimension.
    pub fn evaluate(&self, points: &[Vec<f64>]) -> Result<Vec<f64>> {
        let m = self.check(points)?;
        let norm = ((2.0 * PI).powi(self.d as i32) * self.log_det.exp()).sqrt();
        Ok((0..m)
            .map(|p| {
                (0..self.n)
                    .map(|i| {
                        let diff: Vec<f64> = (0..self.d)
                            .map(|k| self.dataset[k][i] - points[k][p])
                            .collect();
                        let q: f64 = (0..self.d)
                            .map(|a| {
                                (0..self.d)
                                    .map(|b| diff[a] * self.inv_cov[a][b] * diff[b])
                                    .sum::<f64>()
                            })
                            .sum();
                        self.weights[i] * (-0.5 * q).exp()
                    })
                    .sum::<f64>()
                    / norm
            })
            .collect())
    }

    /// The log of the density.
    ///
    /// # Errors
    /// As [`GaussianKde::evaluate`].
    pub fn logpdf(&self, points: &[Vec<f64>]) -> Result<Vec<f64>> {
        Ok(self.evaluate(points)?.into_iter().map(f64::ln).collect())
    }

    fn check(&self, points: &[Vec<f64>]) -> Result<usize> {
        let m = points.first().map_or(0, Vec::len);
        if points.len() != self.d || points.iter().any(|r| r.len() != m) {
            return Err(value_error("points have the wrong dimension"));
        }
        Ok(m)
    }

    /// The integral of the one-dimensional estimate between `low` and `high`.
    ///
    /// # Errors
    /// `ValueError` unless the estimate is one-dimensional.
    pub fn integrate_box_1d(&self, low: f64, high: f64) -> Result<f64> {
        if self.d != 1 {
            return Err(value_error("integrate_box_1d() only handles 1D pdfs"));
        }
        let sd = self.covariance[0][0].sqrt();
        let norm = Frozen::new(Norm, 0.0, 1.0);
        Ok((0..self.n)
            .map(|i| {
                self.weights[i]
                    * (norm.cdf((high - self.dataset[0][i]) / sd)
                        - norm.cdf((low - self.dataset[0][i]) / sd))
            })
            .sum())
    }

    /// The integral of the product of this estimate and `other`.
    ///
    /// # Errors
    /// `ValueError` for estimates of different dimension.
    pub fn integrate_kde(&self, other: &Self) -> Result<f64> {
        if self.d != other.d {
            return Err(value_error("KDEs are not the same dimensionality"));
        }
        let sum_cov: Vec<Vec<f64>> = (0..self.d)
            .map(|a| {
                (0..self.d)
                    .map(|b| self.covariance[a][b] + other.covariance[a][b])
                    .collect()
            })
            .collect();
        let inv = inverse(&sum_cov)?;
        let norm = ((2.0 * PI).powi(self.d as i32) * logdet(&sum_cov)?.exp()).sqrt();
        let mut total = 0.0;
        for i in 0..self.n {
            for j in 0..other.n {
                let diff: Vec<f64> = (0..self.d)
                    .map(|k| self.dataset[k][i] - other.dataset[k][j])
                    .collect();
                let q: f64 = (0..self.d)
                    .map(|a| {
                        (0..self.d)
                            .map(|b| diff[a] * inv[a][b] * diff[b])
                            .sum::<f64>()
                    })
                    .sum();
                total += self.weights[i] * other.weights[j] * (-0.5 * q).exp() / norm;
            }
        }
        Ok(total)
    }

    /// The integral of the estimate times a Gaussian with the given mean and covariance.
    ///
    /// # Errors
    /// `ValueError` for a mean or covariance of the wrong size.
    pub fn integrate_gaussian(&self, mean: &[f64], cov: &[Vec<f64>]) -> Result<f64> {
        if mean.len() != self.d || cov.len() != self.d {
            return Err(value_error("mean and covariance have the wrong size"));
        }
        let sum_cov: Vec<Vec<f64>> = (0..self.d)
            .map(|a| {
                (0..self.d)
                    .map(|b| self.covariance[a][b] + cov[a][b])
                    .collect()
            })
            .collect();
        let inv = inverse(&sum_cov)?;
        let norm = ((2.0 * PI).powi(self.d as i32) * logdet(&sum_cov)?.exp()).sqrt();
        Ok((0..self.n)
            .map(|i| {
                let diff: Vec<f64> = (0..self.d).map(|k| self.dataset[k][i] - mean[k]).collect();
                let q: f64 = (0..self.d)
                    .map(|a| {
                        (0..self.d)
                            .map(|b| diff[a] * inv[a][b] * diff[b])
                            .sum::<f64>()
                    })
                    .sum();
                self.weights[i] * (-0.5 * q).exp() / norm
            })
            .sum())
    }
}
