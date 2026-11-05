//! `scipy.stats.Covariance`: a covariance matrix represented by a factorisation, with whitening and colouring transforms.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A matrix, row by row.
pub type Matrix = Vec<Vec<f64>>;

#[derive(Clone, Debug, PartialEq)]
enum Repr {
    Diagonal {
        sqrt_diagonal: Vec<f64>,
        lp: Vec<f64>,
    },
    Cholesky {
        factor: Matrix,
    },
    Eigen {
        lp: Matrix,
        la: Matrix,
        w: Vec<f64>,
        v: Matrix,
    },
}

/// A covariance matrix held as its diagonal, Cholesky factor or eigendecomposition (`scipy.stats.Covariance`).
#[derive(Clone, Debug, PartialEq)]
pub struct Covariance {
    repr: Repr,
    log_pdet: f64,
    rank: usize,
    n: usize,
}

fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Matrix {
    let (n, k, m) = (a.len(), b.len(), b.first().map_or(0, Vec::len));
    (0..n)
        .map(|i| {
            (0..m)
                .map(|j| (0..k).map(|l| a[i][l] * b[l][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &[Vec<f64>]) -> Matrix {
    let m = a.first().map_or(0, Vec::len);
    (0..m).map(|j| a.iter().map(|r| r[j]).collect()).collect()
}

impl Covariance {
    /// `Covariance.from_diagonal(diagonal)`.
    ///
    /// # Errors
    /// `ValueError` for an empty diagonal.
    pub fn from_diagonal(diagonal: &[f64]) -> Result<Self> {
        if diagonal.is_empty() {
            return Err(value_error("`diagonal` must be a one-dimensional array."));
        }
        let pos: Vec<f64> = diagonal
            .iter()
            .map(|&d| if d <= 0.0 { 1.0 } else { d })
            .collect();
        let lp = diagonal
            .iter()
            .zip(&pos)
            .map(|(&d, &p)| if d <= 0.0 { 0.0 } else { 1.0 / p.sqrt() })
            .collect();
        Ok(Self {
            log_pdet: pos.iter().map(|p| p.ln()).sum(),
            rank: diagonal.iter().filter(|&&d| d > 0.0).count(),
            n: diagonal.len(),
            repr: Repr::Diagonal {
                sqrt_diagonal: diagonal.iter().map(|d| d.sqrt()).collect(),
                lp,
            },
        })
    }

    /// `Covariance.from_cholesky(cholesky)`: `cholesky` is the lower-triangular factor `L` with `covariance = L L^T`.
    ///
    /// # Errors
    /// `ValueError` unless `cholesky` is a non-empty square matrix.
    pub fn from_cholesky(cholesky: &[Vec<f64>]) -> Result<Self> {
        let n = cholesky.len();
        if n == 0 || cholesky.iter().any(|r| r.len() != n) {
            return Err(value_error(
                "`cholesky` must be a square, two-dimensional array.",
            ));
        }
        Ok(Self {
            log_pdet: 2.0 * (0..n).map(|i| cholesky[i][i].ln()).sum::<f64>(),
            rank: n,
            n,
            repr: Repr::Cholesky {
                factor: cholesky.to_vec(),
            },
        })
    }

    /// `Covariance.from_eigendecomposition((eigenvalues, eigenvectors))`: the columns of `eigenvectors` are the eigenvectors.
    ///
    /// # Errors
    /// `ValueError` for incompatible shapes.
    pub fn from_eigendecomposition(eigenvalues: &[f64], eigenvectors: &[Vec<f64>]) -> Result<Self> {
        let n = eigenvalues.len();
        if n == 0 || eigenvectors.len() != n || eigenvectors.iter().any(|r| r.len() != n) {
            return Err(value_error(
                "The shapes of `eigenvalues` and `eigenvectors` must be compatible.",
            ));
        }
        let pos: Vec<f64> = eigenvalues
            .iter()
            .map(|&d| if d <= 0.0 { 1.0 } else { d })
            .collect();
        let recip: Vec<f64> = eigenvalues
            .iter()
            .zip(&pos)
            .map(|(&d, &p)| if d <= 0.0 { 0.0 } else { 1.0 / p.sqrt() })
            .collect();
        let lp = eigenvectors
            .iter()
            .map(|r| r.iter().zip(&recip).map(|(v, s)| v * s).collect())
            .collect();
        let la = eigenvectors
            .iter()
            .map(|r| {
                r.iter()
                    .zip(eigenvalues)
                    .map(|(v, w)| v * w.sqrt())
                    .collect()
            })
            .collect();
        Ok(Self {
            log_pdet: pos.iter().map(|p| p.ln()).sum(),
            rank: eigenvalues.iter().filter(|&&d| d > 0.0).count(),
            n,
            repr: Repr::Eigen {
                lp,
                la,
                w: eigenvalues.to_vec(),
                v: eigenvectors.to_vec(),
            },
        })
    }

    /// The covariance matrix.
    #[must_use]
    pub fn covariance(&self) -> Matrix {
        match &self.repr {
            Repr::Diagonal { sqrt_diagonal, .. } => (0..self.n)
                .map(|i| {
                    (0..self.n)
                        .map(|j| {
                            if i == j {
                                sqrt_diagonal[i].powi(2)
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect(),
            Repr::Cholesky { factor } => matmul(factor, &transpose(factor)),
            Repr::Eigen { w, v, .. } => {
                let vw: Matrix = v
                    .iter()
                    .map(|r| r.iter().zip(w).map(|(a, b)| a * b).collect())
                    .collect();
                matmul(&vw, &transpose(v))
            }
        }
    }

    /// `log_pdet`: the log of the pseudo-determinant.
    #[must_use]
    pub fn log_pdet(&self) -> f64 {
        self.log_pdet
    }

    /// `rank`.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// `shape`: the dimension `n` of the `n x n` matrix.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// `whiten(x)`: transforms the rows of `x` so that their covariance is the identity.
    #[must_use]
    pub fn whiten(&self, x: &[Vec<f64>]) -> Matrix {
        match &self.repr {
            Repr::Diagonal { lp, .. } => x
                .iter()
                .map(|r| r.iter().zip(lp).map(|(a, b)| a * b).collect())
                .collect(),
            Repr::Cholesky { factor } => {
                // solve L y = x for each row (y lower-triangular system)
                x.iter()
                    .map(|row| {
                        let mut y = vec![0.0; self.n];
                        for i in 0..self.n {
                            let s: f64 = (0..i).map(|k| factor[i][k] * y[k]).sum();
                            y[i] = (row[i] - s) / factor[i][i];
                        }
                        y
                    })
                    .collect()
            }
            Repr::Eigen { lp, .. } => matmul(x, lp),
        }
    }

    /// `colorize(x)`: the inverse of [`Covariance::whiten`] on the support.
    #[must_use]
    pub fn colorize(&self, x: &[Vec<f64>]) -> Matrix {
        match &self.repr {
            Repr::Diagonal { sqrt_diagonal, .. } => x
                .iter()
                .map(|r| r.iter().zip(sqrt_diagonal).map(|(a, b)| a * b).collect())
                .collect(),
            Repr::Cholesky { factor } => matmul(x, &transpose(factor)),
            Repr::Eigen { la, .. } => matmul(x, &transpose(la)),
        }
    }
}
