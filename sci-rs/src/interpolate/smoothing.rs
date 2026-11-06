//! `make_smoothing_spline` (penalised cubic smoothing spline) and the Bernstein-basis piecewise polynomial `BPoly`.

use num_rs::ndarray::NdArray;

use super::bspline::BSpline;
use super::ppoly::{Extrapolate, PPoly};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.interpolate.make_smoothing_spline(x, y, w, lam)` for a given `lam`: the cubic spline minimising
/// `sum w_i (y_i - f(x_i))^2 + lam * integral f''(t)^2 dt`, with knots at the data.
///
/// # Errors
/// `ValueError` for fewer than 5 points, non-increasing `x`, mismatched lengths, negative `lam` or non-positive weights.
pub fn make_smoothing_spline(x: &[f64], y: &[f64], w: Option<&[f64]>, lam: f64) -> Result<BSpline> {
    let m = x.len();
    if y.len() != m || w.is_some_and(|w| w.len() != m) {
        return Err(value_error("x, y and w must have the same length."));
    }
    if m < 5 {
        return Err(value_error("`x` and `y` should have at least 5 points."));
    }
    if x.windows(2).any(|v| v[1] <= v[0]) {
        return Err(value_error("``x`` should be an ascending array"));
    }
    if lam < 0.0 {
        return Err(value_error(
            "Regularization parameter should be non-negative",
        ));
    }
    let w: Vec<f64> = w.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
    if w.iter().any(|v| *v <= 0.0) {
        return Err(value_error("Invalid vector of weights"));
    }
    let mut t = vec![x[0]; 3];
    t.extend_from_slice(x);
    t.extend(std::iter::repeat_n(x[m - 1], 3));
    let n = t.len() - 4;
    let mut unit = BSpline {
        t: t.clone(),
        c: vec![0.0; n],
        k: 3,
        extrapolate: Extrapolate::Yes,
    };
    // The matrices are banded (a cubic B-spline overlaps three others), so only the 4 x 4 block of the basis functions that
    // are not zero on an interval or at a point is touched; the sums are those of the dense matrices, with zeros left out.
    // `ab` holds the upper triangle in the band form of `solveh_banded`: ab[3 + p - q][q] = A[p][q] for p <= q.
    let add = |ab: &mut Vec<f64>, lo: usize, f: &dyn Fn(usize, usize) -> f64| {
        for q in lo..lo + 4 {
            for p in lo..=q {
                ab[(3 + p - q) * n + q] += f(p - lo, q - lo);
            }
        }
    };
    // the penalty matrix: B'' is linear between knots, so two Gauss points integrate its products exactly
    let g = 0.5 / 3f64.sqrt();
    let mut omega = vec![0.0; 4 * n];
    for i in 0..m - 1 {
        let (h, mid) = (x[i + 1] - x[i], 0.5 * (x[i] + x[i + 1]));
        let pts = [mid - h * g, mid + h * g];
        let (lo, d0) = unit.basis_row(pts[0], 2);
        let (_, d1) = unit.basis_row(pts[1], 2);
        add(&mut omega, lo, &|p, q| {
            0.5 * h * (d0[p] * d0[q] + d1[p] * d1[q])
        });
    }
    let mut lhs: Vec<f64> = omega.iter().map(|v| v * lam).collect();
    let mut rhs = vec![0.0; n];
    for r in 0..m {
        let (lo, row) = unit.basis_row(x[r], 0);
        for p in 0..4 {
            rhs[lo + p] += row[p] * w[r] * y[r];
        }
        add(&mut lhs, lo, &|p, q| row[p] * w[r] * row[q]);
    }
    let sol = crate::linalg::solveh_banded(
        &NdArray::from_vec(lhs, &[4, n])?,
        &NdArray::from_values(rhs),
        false,
    )?;
    BSpline::new(t, sol.to_vec(), 3, Extrapolate::Yes)
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |acc, i| acc * i as f64)
}

/// `scipy.interpolate.BPoly`: a piecewise polynomial in the Bernstein basis; on `x[i] <= t < x[i + 1]` it is
/// `sum_a c[a][i] C(k-1, a) s^a (1-s)^(k-1-a)` with `s = (t - x[i]) / (x[i + 1] - x[i])`.
#[derive(Clone, Debug, PartialEq)]
pub struct BPoly {
    /// Coefficients: `c[a][i]`.
    pub c: Vec<Vec<f64>>,
    /// The breakpoints, strictly increasing.
    pub x: Vec<f64>,
    /// What happens outside the span.
    pub extrapolate: Extrapolate,
}

impl BPoly {
    /// Builds it from coefficients and breakpoints.
    ///
    /// # Errors
    /// `ValueError` for bad shapes or breakpoints that do not increase.
    pub fn new(c: Vec<Vec<f64>>, x: Vec<f64>, extrapolate: Extrapolate) -> Result<Self> {
        if c.is_empty() || x.len() < 2 || c.iter().any(|r| r.len() != x.len() - 1) {
            return Err(value_error(
                "c must have one column per interval, and x at least two breakpoints",
            ));
        }
        if x.windows(2).any(|v| v[1] <= v[0]) {
            return Err(value_error("`x` must be strictly increasing."));
        }
        Ok(Self { c, x, extrapolate })
    }

    /// `BPoly.from_derivatives(xi, yi)`: the piecewise polynomial with the values and derivatives `yi[i]` (`yi[i][q]` is the
    /// `q`-th derivative) at `xi[i]`, of the lowest degree that fits; every point must give the same number of derivatives.
    ///
    /// # Errors
    /// `ValueError` for bad shapes or unequal derivative counts.
    pub fn from_derivatives(xi: &[f64], yi: &[Vec<f64>], extrapolate: Extrapolate) -> Result<Self> {
        if xi.len() != yi.len() || xi.len() < 2 {
            return Err(value_error("xi and yi need the same length, at least two"));
        }
        let q = yi[0].len();
        if q == 0 || yi.iter().any(|r| r.len() != q) {
            return Err(value_error(
                "every point needs the same, non-zero, number of derivatives",
            ));
        }
        let n = 2 * q - 1;
        let mut c = vec![vec![0.0; xi.len() - 1]; n + 1];
        for i in 0..xi.len() - 1 {
            let h = xi[i + 1] - xi[i];
            let mut col = vec![0.0; n + 1];
            for r in 0..q {
                let scale = factorial(n - r) / factorial(n) * h.powi(r as i32);
                let mut v = yi[i][r] * scale;
                for (j, cj) in col.iter().enumerate().take(r) {
                    v -= if (j + r) % 2 == 0 { 1.0 } else { -1.0 } * binomial(r, j) * cj;
                }
                col[r] = v;
            }
            for r in 0..q {
                let scale = factorial(n - r) / factorial(n) * h.powi(r as i32);
                let mut v = yi[i + 1][r] * scale;
                for j in 1..=r {
                    v -=
                        if (j + r) % 2 == 0 { 1.0 } else { -1.0 } * binomial(r, j) * col[j + n - r];
                }
                col[n - r] = if r % 2 == 0 { v } else { -v };
            }
            for (a, v) in col.into_iter().enumerate() {
                c[a][i] = v;
            }
        }
        Self::new(c, xi.to_vec(), extrapolate)
    }

    /// `BPoly.from_power_basis(pp)`: the same function in the Bernstein basis.
    ///
    /// # Errors
    /// None for a valid `PPoly`.
    pub fn from_power_basis(pp: &PPoly) -> Result<Self> {
        let k = pp.c.len();
        let m = pp.x.len() - 1;
        let mut c = vec![vec![0.0; m]; k];
        for i in 0..m {
            let h = pp.x[i + 1] - pp.x[i];
            // power coefficient of s^p is pp.c[k - 1 - p][i] * h^p
            for (j, row) in c.iter_mut().enumerate() {
                row[i] = (0..=j)
                    .map(|p| {
                        binomial(j, p) / binomial(k - 1, p) * pp.c[k - 1 - p][i] * h.powi(p as i32)
                    })
                    .sum();
            }
        }
        Self::new(c, pp.x.clone(), pp.extrapolate)
    }

    fn interval(&self, t: f64, extrapolate: bool) -> Option<usize> {
        let n = self.x.len() - 1;
        if t.is_nan() || (!extrapolate && (t < self.x[0] || t > self.x[n])) {
            return None;
        }
        Some(
            self.x
                .partition_point(|&v| v <= t)
                .saturating_sub(1)
                .min(n - 1),
        )
    }

    /// The value at `t`.
    #[must_use]
    pub fn eval(&self, t: f64) -> f64 {
        let extra = !matches!(self.extrapolate, Extrapolate::No);
        let Some(i) = self.interval(t, extra) else {
            return f64::NAN;
        };
        let k = self.c.len() - 1;
        let s = (t - self.x[i]) / (self.x[i + 1] - self.x[i]);
        (0..=k)
            .map(|a| {
                self.c[a][i] * binomial(k, a) * s.powi(a as i32) * (1.0 - s).powi((k - a) as i32)
            })
            .sum()
    }

    /// The value at every `t`.
    #[must_use]
    pub fn eval_all(&self, t: &[f64]) -> Vec<f64> {
        t.iter().map(|&v| self.eval(v)).collect()
    }

    /// The derivative of order `nu`.
    #[must_use]
    pub fn derivative(&self, nu: usize) -> Self {
        let mut c = self.c.clone();
        let mut deg = self.c.len() - 1;
        for _ in 0..nu {
            if deg == 0 {
                c = vec![vec![0.0; self.x.len() - 1]];
                break;
            }
            let next: Vec<Vec<f64>> = (0..deg)
                .map(|a| {
                    c[a + 1]
                        .iter()
                        .zip(&c[a])
                        .zip(self.x.windows(2))
                        .map(|((hi, lo), xs)| deg as f64 * (hi - lo) / (xs[1] - xs[0]))
                        .collect()
                })
                .collect();
            c = next;
            deg -= 1;
        }
        Self {
            c,
            x: self.x.clone(),
            extrapolate: self.extrapolate,
        }
    }

    /// The integral over `[a, b]` (extrapolating if the polynomial does).
    ///
    /// # Errors
    /// `ValueError` outside the span when extrapolation is off.
    pub fn integrate(&self, a: f64, b: f64) -> Result<f64> {
        if a > b {
            return self.integrate(b, a).map(|v| -v);
        }
        let n = self.x.len() - 1;
        if !matches!(self.extrapolate, Extrapolate::Yes) && (a < self.x[0] || b > self.x[n]) {
            return Err(value_error("integration limits outside the span"));
        }
        let k = self.c.len();
        let mut total = 0.0;
        for i in 0..n {
            let lo = if i == 0 { a } else { a.max(self.x[i]) };
            let hi = if i == n - 1 { b } else { b.min(self.x[i + 1]) };
            if hi <= lo {
                continue;
            }
            let h = self.x[i + 1] - self.x[i];
            let (s0, s1) = ((lo - self.x[i]) / h, (hi - self.x[i]) / h);
            // the antiderivative in s: the Bernstein antiderivative has coefficients cumulated over c / k
            let mut acc = 0.0;
            let mut anti = vec![0.0; k + 1];
            for a_ in 0..k {
                acc += self.c[a_][i] / k as f64;
                anti[a_ + 1] = acc;
            }
            let bern = |s: f64| {
                (0..=k)
                    .map(|a_| {
                        anti[a_]
                            * binomial(k, a_)
                            * s.powi(a_ as i32)
                            * (1.0 - s).powi((k - a_) as i32)
                    })
                    .sum::<f64>()
            };
            total += h * (bern(s1) - bern(s0));
        }
        Ok(total)
    }
}
