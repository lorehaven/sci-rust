//! Tensor-product splines in several dimensions: `NdBSpline` and `NdPPoly`.

use super::bspline::BSpline;
use super::ppoly::Extrapolate;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.interpolate.NdBSpline(t, c, k)`: a tensor-product B-spline `sum c[i1, .., id] prod B_{i_j}(x_j)`.
#[derive(Clone, Debug)]
pub struct NdBSpline {
    t: Vec<Vec<f64>>,
    k: Vec<usize>,
    shape: Vec<usize>,
    c: Vec<f64>,
}

impl NdBSpline {
    /// The spline with knot vectors `t[j]`, degrees `k[j]` and coefficients `c` (row-major, shape `n_j = len(t[j]) - k[j] - 1`).
    ///
    /// # Errors
    /// `ValueError` for inconsistent lengths, too few knots, or a coefficient array of the wrong size.
    pub fn new(t: Vec<Vec<f64>>, c: Vec<f64>, k: Vec<usize>) -> Result<Self> {
        if t.len() != k.len() || t.is_empty() {
            return Err(value_error("`t` and `k` must have one entry per dimension"));
        }
        let mut shape = Vec::new();
        for (tj, &kj) in t.iter().zip(&k) {
            if tj.len() < 2 * kj + 2 {
                return Err(value_error(format!(
                    "Need at least {} knots for degree {kj}",
                    2 * kj + 2
                )));
            }
            shape.push(tj.len() - kj - 1);
        }
        if c.len() != shape.iter().product::<usize>() {
            return Err(value_error(
                "the coefficient array does not match the knots",
            ));
        }
        Ok(Self { t, k, shape, c })
    }

    /// The values of all basis functions of dimension `d` (or their `nu`-th derivative) at `x`.
    fn basis(&self, d: usize, x: f64, nu: usize) -> Vec<f64> {
        let n = self.shape[d];
        (0..n)
            .map(|i| {
                let mut unit = vec![0.0; n];
                unit[i] = 1.0;
                BSpline::new(self.t[d].clone(), unit, self.k[d], Extrapolate::Yes)
                    .map_or(f64::NAN, |b| b.eval_nu(x, nu))
            })
            .collect()
    }

    /// `spline(xi, nu=)`: the value (or the mixed derivative of orders `nu`) at the point `x`.
    ///
    /// # Errors
    /// `ValueError` if `x` or `nu` has the wrong length.
    pub fn eval(&self, x: &[f64], nu: Option<&[usize]>) -> Result<f64> {
        let d = self.t.len();
        if x.len() != d || nu.is_some_and(|n| n.len() != d) {
            return Err(value_error(
                "the point and `nu` must have one entry per dimension",
            ));
        }
        let bases: Vec<Vec<f64>> = (0..d)
            .map(|j| self.basis(j, x[j], nu.map_or(0, |n| n[j])))
            .collect();
        let mut total = 0.0;
        let mut idx = vec![0usize; d];
        for (flat, &coef) in self.c.iter().enumerate() {
            let mut rem = flat;
            for j in (0..d).rev() {
                idx[j] = rem % self.shape[j];
                rem /= self.shape[j];
            }
            if coef != 0.0 {
                total += coef * (0..d).map(|j| bases[j][idx[j]]).product::<f64>();
            }
        }
        Ok(total)
    }
}

/// `scipy.interpolate.NdPPoly(c, x)`: a piecewise tensor-product polynomial.
#[derive(Clone, Debug)]
pub struct NdPPoly {
    c: Vec<f64>,
    k: Vec<usize>,
    x: Vec<Vec<f64>>,
    extrapolate: bool,
}

impl NdPPoly {
    /// The polynomial with coefficients `c` of shape `(k_1, .., k_d, m_1, .., m_d)` (row-major, `m_j = len(x[j]) - 1`) on the
    /// breakpoints `x[j]`; `k` gives the numbers of coefficients per dimension. Pieces are extended beyond the ends when
    /// `extrapolate` is true.
    ///
    /// # Errors
    /// `ValueError` for inconsistent sizes or non-increasing breakpoints.
    pub fn new(c: Vec<f64>, k: Vec<usize>, x: Vec<Vec<f64>>, extrapolate: bool) -> Result<Self> {
        if k.len() != x.len() || k.is_empty() {
            return Err(value_error("`k` and `x` must have one entry per dimension"));
        }
        let mut total = 1;
        for (kj, xj) in k.iter().zip(&x) {
            if xj.len() < 2 || xj.windows(2).any(|w| w[1] <= w[0]) {
                return Err(value_error("breakpoints must be strictly increasing"));
            }
            total *= kj * (xj.len() - 1);
        }
        if c.len() != total {
            return Err(value_error(
                "the coefficient array does not match the breakpoints",
            ));
        }
        Ok(Self {
            c,
            k,
            x,
            extrapolate,
        })
    }

    /// `p(xi, nu=)`: the value (or the mixed derivative of orders `nu`) at the point `xi`.
    ///
    /// # Errors
    /// `ValueError` if `xi` or `nu` has the wrong length.
    pub fn eval(&self, xi: &[f64], nu: Option<&[usize]>) -> Result<f64> {
        let d = self.k.len();
        if xi.len() != d || nu.is_some_and(|n| n.len() != d) {
            return Err(value_error(
                "the point and `nu` must have one entry per dimension",
            ));
        }
        let mut piece = vec![0usize; d];
        for j in 0..d {
            let m = self.x[j].len() - 1;
            if !self.extrapolate && (xi[j] < self.x[j][0] || xi[j] > self.x[j][m]) || xi[j].is_nan()
            {
                return Ok(f64::NAN);
            }
            piece[j] = self.x[j]
                .partition_point(|&v| v <= xi[j])
                .saturating_sub(1)
                .min(m - 1);
        }
        // weights of each power in each dimension
        let weights: Vec<Vec<f64>> = (0..d)
            .map(|j| {
                let s = xi[j] - self.x[j][piece[j]];
                let order = nu.map_or(0, |n| n[j]);
                (0..self.k[j])
                    .map(|a| {
                        let p = self.k[j] - 1 - a;
                        if p < order {
                            0.0
                        } else {
                            let ff: f64 = (0..order).map(|i| (p - i) as f64).product();
                            ff * s.powi(i32::try_from(p - order).unwrap_or(0))
                        }
                    })
                    .collect()
            })
            .collect();
        let m: Vec<usize> = (0..d).map(|j| self.x[j].len() - 1).collect();
        let mut total = 0.0;
        let mut idx = vec![0usize; d];
        let kprod: usize = self.k.iter().product();
        for a_flat in 0..kprod {
            let mut rem = a_flat;
            for j in (0..d).rev() {
                idx[j] = rem % self.k[j];
                rem /= self.k[j];
            }
            let mut flat = a_flat;
            for j in 0..d {
                flat = flat * m[j] + piece[j];
            }
            total += self.c[flat] * (0..d).map(|j| weights[j][idx[j]]).product::<f64>();
        }
        Ok(total)
    }
}
