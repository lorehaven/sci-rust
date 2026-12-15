//! `scipy.stats.gaussian_kde`: Gaussian kernel density estimation (evaluation, integration; resampling is not provided).

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use crate::widest::widened;
use std::f64::consts::PI;

use num_rs::ndarray::NdArray;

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
        let (d, n) = (self.d, self.n);
        let mut diffs = vec![vec![0.0; n]; d];
        let mut q = vec![0.0; n];
        let mut row = vec![0.0; n];
        let mut out = Vec::with_capacity(m);
        for p in 0..m {
            for k in 0..d {
                shifted_difference(&mut diffs[k], &self.dataset[k], points[k][p]);
            }
            q.fill(0.0);
            for a in 0..d {
                row.fill(0.0);
                for b in 0..d {
                    add_scaled_product(&mut row, &diffs[a], &diffs[b], self.inv_cov[a][b]);
                }
                add_assign(&mut q, &row);
            }
            // the exponentials of the whole row at once, through the vectorised `exp` of `num-rs`
            half_negate(&mut q);
            let e = num_rs::exp(&NdArray::from_values(std::mem::take(&mut q))).to_vec();
            out.push(weighted_sum(&self.weights, &e) / norm);
            q = e;
        }
        Ok(out)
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

widened! {
    /// `out[i] = data[i] - x`.
    #[inline(never)]
    fn shifted_difference(out: &mut [f64], data: &[f64], x: f64) {
        for (o, &v) in out.iter_mut().zip(data) {
            *o = v - x;
        }
    }
}

widened! {
    /// `acc[i] += u[i] * c * v[i]`, in the multiplication order of the scalar form `diff[a] * inv[a][b] * diff[b]`.
    #[inline(never)]
    fn add_scaled_product(acc: &mut [f64], u: &[f64], v: &[f64], c: f64) {
        let n = acc.len();
        let (u, v) = (&u[..n], &v[..n]);
        for i in 0..n {
            acc[i] += u[i] * c * v[i];
        }
    }
}

widened! {
    /// `acc[i] += x[i]`.
    #[inline(never)]
    fn add_assign(acc: &mut [f64], x: &[f64]) {
        for (a, &v) in acc.iter_mut().zip(x) {
            *a += v;
        }
    }
}

widened! {
    /// `x[i] *= -0.5`.
    #[inline(never)]
    fn half_negate(x: &mut [f64]) {
        for v in x {
            *v *= -0.5;
        }
    }
}

/// `sum_i w[i] * e[i]`, summed in order.
#[inline(never)]
fn weighted_sum(w: &[f64], e: &[f64]) -> f64 {
    w.iter().zip(e).map(|(w, e)| w * e).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    /// The straightforward evaluation, point by point.
    fn naive(k: &GaussianKde, points: &[Vec<f64>]) -> Vec<f64> {
        let norm = ((2.0 * PI).powi(k.d as i32) * k.log_det.exp()).sqrt();
        (0..points[0].len())
            .map(|p| {
                (0..k.n)
                    .map(|i| {
                        let diff: Vec<f64> =
                            (0..k.d).map(|j| k.dataset[j][i] - points[j][p]).collect();
                        let mut q = 0.0;
                        for a in 0..k.d {
                            for b in 0..k.d {
                                q += diff[a] * k.inv_cov[a][b] * diff[b];
                            }
                        }
                        k.weights[i] * (-0.5 * q).exp()
                    })
                    .sum::<f64>()
                    / norm
            })
            .collect()
    }

    #[test]
    fn evaluate_matches_the_pointwise_form() {
        let mut s = 3;
        for (d, n, m, weighted) in [
            (1, 2, 1, false),
            (1, 50, 17, false),
            (2, 40, 9, true),
            (3, 30, 5, false),
        ] {
            let data: Vec<Vec<f64>> = (0..d)
                .map(|_| (0..n).map(|_| rnd(&mut s)).collect())
                .collect();
            let w: Vec<f64> = (0..n).map(|_| rnd(&mut s) + 0.6).collect();
            let kde =
                GaussianKde::new(&data, weighted.then_some(&w[..]), Bandwidth::Scott).unwrap();
            let pts: Vec<Vec<f64>> = (0..d)
                .map(|_| (0..m).map(|_| 2.0 * rnd(&mut s)).collect())
                .collect();
            let got = kde.evaluate(&pts).unwrap();
            let want = naive(&kde, &pts);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-14 * w.abs().max(1e-300) + 1e-300,
                    "{g} vs {w}"
                );
            }
        }
    }

    #[test]
    fn evaluate_edge_cases() {
        let kde = GaussianKde::new(&[vec![0.0, 1.0, 2.5]], None, Bandwidth::Scott).unwrap();
        assert!(kde.evaluate(&[vec![]]).unwrap().is_empty());
        assert!(kde.evaluate(&[vec![f64::NAN]]).unwrap()[0].is_nan());
        assert!(kde.evaluate(&[vec![0.0], vec![1.0]]).is_err());
        assert_eq!(kde.evaluate(&[vec![1e9]]).unwrap()[0], 0.0);
    }
}
