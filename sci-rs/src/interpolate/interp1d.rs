//! `scipy.interpolate.interp1d` and the polynomial interpolators `lagrange`, `BarycentricInterpolator`, `KroghInterpolator`.

use super::bspline::{BSpline, SplineBc, make_interp_spline};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The kind of interpolation of [`Interp1d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Piecewise linear.
    Linear,
    /// The nearest neighbour (ties go down).
    Nearest,
    /// The nearest neighbour (ties go up).
    NearestUp,
    /// The previous point.
    Previous,
    /// The next point.
    Next,
    /// A spline of this order (0 zero-order, 1 slinear, 2 quadratic, 3 cubic).
    Spline(usize),
}

/// What [`Interp1d`] gives outside the range of the data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fill {
    /// NaN (the default).
    Nan,
    /// One value.
    Value(f64),
    /// One value below the range and one above.
    Pair(f64, f64),
    /// Extrapolate.
    Extrapolate,
}

/// A one-dimensional interpolation function.
#[derive(Clone, Debug)]
pub struct Interp1d {
    x: Vec<f64>,
    y: Vec<f64>,
    kind: Kind,
    fill: Fill,
    bounds_error: bool,
    spline: Option<BSpline>,
    /// For the linear kind, each interval as `[x_lo, slope, y_lo, x_hi]` (one record to read per query).
    intervals: Vec<[f64; 4]>,
}

impl Interp1d {
    /// `interp1d(x, y, kind, fill_value, bounds_error, assume_sorted)`.
    ///
    /// # Errors
    /// `ValueError` for data of different lengths, too few points, or a spline that cannot be built.
    pub fn new(
        x: &[f64],
        y: &[f64],
        kind: Kind,
        fill: Fill,
        bounds_error: Option<bool>,
        assume_sorted: bool,
    ) -> Result<Self> {
        if x.len() != y.len() {
            return Err(value_error(
                "x and y arrays must be equal length along interpolation axis.",
            ));
        }
        let (mut xs, mut ys) = (x.to_vec(), y.to_vec());
        if !assume_sorted {
            let mut idx: Vec<usize> = (0..x.len()).collect();
            idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
            xs = idx.iter().map(|&i| x[i]).collect();
            ys = idx.iter().map(|&i| y[i]).collect();
        }
        let minval = match kind {
            Kind::Spline(k) => k + 1,
            _ => 1,
        };
        if xs.len() < minval {
            return Err(value_error(format!(
                "The number of derivatives at boundaries does not match: expected {minval} points, got {}",
                xs.len()
            )));
        }
        let bounds_error = bounds_error.unwrap_or(fill != Fill::Extrapolate);
        if fill == Fill::Extrapolate && bounds_error {
            return Err(value_error(
                "Cannot extrapolate and raise at the same time.",
            ));
        }
        let spline = match kind {
            Kind::Spline(k) => Some(make_interp_spline(
                &xs,
                &ys,
                k,
                None,
                (&SplineBc::NotAKnot, &SplineBc::NotAKnot),
            )?),
            _ => None,
        };
        let intervals = if kind == Kind::Linear {
            (1..xs.len())
                .map(|i| {
                    let slope = (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]);
                    [xs[i - 1], slope, ys[i - 1], xs[i]]
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            x: xs,
            y: ys,
            kind,
            fill,
            bounds_error,
            spline,
            intervals,
        })
    }

    fn call_one(&self, v: f64, hint: &mut usize) -> f64 {
        let n = self.x.len();
        match self.kind {
            Kind::Linear => {
                if n == 1 {
                    return self.y[0];
                }
                // the interval with x_lo < v <= x_hi (the first for anything below its end): the previous call's interval first, then the
                // next one (queries are mostly sorted), then a search
                let inside = |r: &[f64; 4]| r[0] < v && v <= r[3];
                let h = *hint;
                let found = self
                    .intervals
                    .get(h)
                    .filter(|r| inside(r))
                    .map(|r| (h, *r))
                    .or_else(|| {
                        self.intervals
                            .get(h + 1)
                            .filter(|r| inside(r))
                            .map(|r| (h + 1, *r))
                    });
                let (lo, r) = found.unwrap_or_else(|| {
                    let lo = self.x.partition_point(|&p| p < v).clamp(1, n - 1) - 1;
                    (lo, self.intervals[lo])
                });
                *hint = lo;
                r[1] * (v - r[0]) + r[2]
            }
            Kind::Nearest | Kind::NearestUp => {
                if n == 1 {
                    return self.y[0];
                }
                let bds: Vec<f64> = (0..n - 1)
                    .map(|i| self.x[i + 1] / 2.0 + self.x[i] / 2.0)
                    .collect();
                let idx = if self.kind == Kind::Nearest {
                    bds.partition_point(|&p| p < v)
                } else {
                    bds.partition_point(|&p| p <= v)
                };
                self.y[idx]
            }
            Kind::Previous => {
                let idx = self.x.partition_point(|&p| p <= v).clamp(1, n);
                self.y[idx - 1]
            }
            Kind::Next => {
                let idx = self.x.partition_point(|&p| p < v).min(n - 1);
                self.y[idx]
            }
            Kind::Spline(_) => self
                .spline
                .as_ref()
                .map_or(f64::NAN, |s| s.eval_hint(v, hint)),
        }
    }

    /// The interpolated values at `xnew`.
    ///
    /// # Errors
    /// `ValueError` if a point is outside the range and `bounds_error` is set.
    pub fn eval(&self, xnew: &[f64]) -> Result<Vec<f64>> {
        let (lo, hi) = (self.x[0], self.x[self.x.len() - 1]);
        let (fill_lo, fill_hi) = match self.fill {
            Fill::Nan => (f64::NAN, f64::NAN),
            Fill::Value(v) => (v, v),
            Fill::Pair(a, b) => (a, b),
            Fill::Extrapolate => (f64::NAN, f64::NAN),
        };
        let mut out = Vec::with_capacity(xnew.len());
        let mut hint = 0;
        for &v in xnew {
            if v.is_nan() {
                out.push(f64::NAN);
            } else if v < lo {
                if self.bounds_error {
                    return Err(value_error(format!(
                        "A value ({v}) in x_new is below the interpolation range's minimum value ({lo})."
                    )));
                }
                out.push(
                    if self.fill == Fill::Extrapolate && self.kind != Kind::Previous {
                        self.call_one(v, &mut hint)
                    } else {
                        fill_lo
                    },
                );
            } else if v > hi {
                if self.bounds_error {
                    return Err(value_error(format!(
                        "A value ({v}) in x_new is above the interpolation range's maximum value ({hi})."
                    )));
                }
                out.push(
                    if self.fill == Fill::Extrapolate && self.kind != Kind::Next {
                        self.call_one(v, &mut hint)
                    } else {
                        fill_hi
                    },
                );
            } else {
                out.push(self.call_one(v, &mut hint));
            }
        }
        Ok(out)
    }
}

/// `scipy.interpolate.lagrange(x, w)`: the coefficients (highest degree first) of the Lagrange interpolating polynomial.
#[must_use]
pub fn lagrange(x: &[f64], w: &[f64]) -> Vec<f64> {
    let m = x.len();
    let mut p = vec![0.0];
    for j in 0..m {
        let mut pt = vec![w[j]];
        for (k, xk) in x.iter().enumerate() {
            if k == j {
                continue;
            }
            let fac = x[j] - xk;
            // pt *= poly1d([1.0, -x[k]]) / fac
            let lin = [1.0 / fac, -xk / fac];
            let mut prod = vec![0.0; pt.len() + 1];
            for (a, &pa) in pt.iter().enumerate() {
                for (b, &lb) in lin.iter().enumerate() {
                    prod[a + b] += pa * lb;
                }
            }
            pt = prod;
        }
        // p += pt
        let len = p.len().max(pt.len());
        let mut sum = vec![0.0; len];
        for (i, v) in p.iter().enumerate() {
            sum[len - p.len() + i] += v;
        }
        for (i, v) in pt.iter().enumerate() {
            sum[len - pt.len() + i] += v;
        }
        p = sum;
    }
    p
}

/// `scipy.interpolate.BarycentricInterpolator`: the polynomial through the points in barycentric form.
#[derive(Clone, Debug)]
pub struct BarycentricInterpolator {
    xi: Vec<f64>,
    yi: Vec<f64>,
    wi: Vec<f64>,
}

impl BarycentricInterpolator {
    /// Builds the interpolator.
    ///
    /// # Errors
    /// `ValueError` for data of different lengths.
    pub fn new(xi: &[f64], yi: &[f64]) -> Result<Self> {
        if xi.len() != yi.len() {
            return Err(value_error("Shapes of x and y are incompatible."));
        }
        let n = xi.len();
        let mut wi = vec![0.0; n];
        if n > 0 {
            wi[0] = 1.0;
        }
        for j in 1..n {
            for i in 0..j {
                wi[i] *= xi[j] - xi[i];
            }
            wi[j] = xi[..j].iter().map(|v| v - xi[j]).product();
        }
        for w in &mut wi {
            *w = 1.0 / *w;
        }
        Ok(Self {
            xi: xi.to_vec(),
            yi: yi.to_vec(),
            wi,
        })
    }

    /// The value at `x`.
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        if let Some(i) = self.xi.iter().position(|&v| v == x) {
            return self.yi[i];
        }
        let c: Vec<f64> = self
            .xi
            .iter()
            .zip(&self.wi)
            .map(|(xi, w)| w / (x - xi))
            .collect();
        let num: f64 = c.iter().zip(&self.yi).map(|(a, b)| a * b).sum();
        num / c.iter().sum::<f64>()
    }
}

/// `scipy.interpolate.KroghInterpolator` for distinct abscissae: the interpolating polynomial in Newton form.
#[derive(Clone, Debug)]
pub struct KroghInterpolator {
    xi: Vec<f64>,
    c: Vec<f64>,
}

impl KroghInterpolator {
    /// Builds the interpolator.
    ///
    /// # Errors
    /// `ValueError` for data of different lengths.
    pub fn new(xi: &[f64], yi: &[f64]) -> Result<Self> {
        if xi.len() != yi.len() {
            return Err(value_error("Shapes of x and y are incompatible."));
        }
        let n = xi.len();
        let mut c = yi.to_vec();
        for k in 1..n {
            for j in (k..n).rev() {
                c[j] = (c[j] - c[j - 1]) / (xi[j] - xi[j - k]);
            }
        }
        Ok(Self { xi: xi.to_vec(), c })
    }

    /// The value at `x`.
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        let n = self.c.len();
        let mut p = self.c[0];
        let mut pi = 1.0;
        for k in 1..n {
            pi *= x - self.xi[k - 1];
            p += pi * self.c[k];
        }
        p
    }
}
