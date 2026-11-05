//! Interpolation of two-dimensional data: `RectBivariateSpline` (interpolating, `s = 0`) on a rectangular grid and `griddata`
//! (`nearest` and `linear`) on scattered points.

#![allow(clippy::needless_range_loop)]

use super::bspline::{BSpline, SplineBc, make_interp_spline};
use super::ppoly::Extrapolate;
use crate::spatial::Delaunay;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.interpolate.RectBivariateSpline(x, y, z, kx, ky, s=0)`: the tensor-product interpolating spline of values on a grid.
#[derive(Clone, Debug)]
pub struct RectBivariateSpline {
    tx: Vec<f64>,
    ty: Vec<f64>,
    kx: usize,
    ky: usize,
    /// The coefficients, `coef[a][b]`.
    coef: Vec<Vec<f64>>,
    x_range: (f64, f64),
    y_range: (f64, f64),
}

impl RectBivariateSpline {
    /// Fits the spline to `z[i][j]` at `(x[i], y[j])`.
    ///
    /// # Errors
    /// `ValueError` for shapes that do not fit, unsorted grids, or too few points for the degrees.
    pub fn new(x: &[f64], y: &[f64], z: &[Vec<f64>], kx: usize, ky: usize) -> Result<Self> {
        if z.len() != x.len() || z.iter().any(|r| r.len() != y.len()) {
            return Err(value_error(
                "x dimension of z must have same number of elements as x",
            ));
        }
        if x.len() <= kx || y.len() <= ky {
            return Err(value_error(
                "x and y must have more points than the degrees",
            ));
        }
        let nb = (&SplineBc::NotAKnot, &SplineBc::NotAKnot);
        // along y for every row of z, then along x for every coefficient column
        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(x.len());
        let mut ty = Vec::new();
        for r in z {
            let s = make_interp_spline(y, r, ky, None, nb)?;
            ty = s.t.clone();
            rows.push(s.c[..y.len()].to_vec());
        }
        let nyc = y.len();
        let mut coef = vec![vec![0.0; nyc]; x.len()];
        let mut tx = Vec::new();
        for b in 0..nyc {
            let col: Vec<f64> = rows.iter().map(|r| r[b]).collect();
            let s = make_interp_spline(x, &col, kx, None, nb)?;
            tx = s.t.clone();
            for a in 0..x.len() {
                coef[a][b] = s.c[a];
            }
        }
        Ok(Self {
            tx,
            ty,
            kx,
            ky,
            coef,
            x_range: (x[0], x[x.len() - 1]),
            y_range: (y[0], y[y.len() - 1]),
        })
    }

    fn basis(t: &[f64], k: usize, n: usize, a: usize, v: f64, nu: usize) -> f64 {
        let mut c = vec![0.0; n];
        c[a] = 1.0;
        BSpline::new(t.to_vec(), c, k, Extrapolate::Yes).map_or(f64::NAN, |s| s.eval_nu(v, nu))
    }

    /// The `(dx, dy)`-th partial derivative at one point (values outside the grid are clamped to its edge, as FITPACK does).
    ///
    /// # Errors
    /// `ValueError` unless `dx < kx` and `dy < ky`.
    pub fn ev(&self, xi: f64, yi: f64, dx: usize, dy: usize) -> Result<f64> {
        if dx >= self.kx || dy >= self.ky {
            return Err(value_error(
                "order of derivative must be 0 <= dx < kx and 0 <= dy < ky",
            ));
        }
        Ok(self.eval_point(xi, yi, dx, dy))
    }

    fn eval_point(&self, xi: f64, yi: f64, dx: usize, dy: usize) -> f64 {
        let xc = xi.clamp(self.x_range.0, self.x_range.1);
        let yc = yi.clamp(self.y_range.0, self.y_range.1);
        let (nx, ny) = (self.coef.len(), self.coef[0].len());
        let bx: Vec<f64> = (0..nx)
            .map(|a| Self::basis(&self.tx, self.kx, nx, a, xc, dx))
            .collect();
        let by: Vec<f64> = (0..ny)
            .map(|b| Self::basis(&self.ty, self.ky, ny, b, yc, dy))
            .collect();
        let mut total = 0.0;
        for a in 0..nx {
            if bx[a] == 0.0 {
                continue;
            }
            for b in 0..ny {
                total += self.coef[a][b] * bx[a] * by[b];
            }
        }
        total
    }

    /// The values on the grid of `xs` times `ys` (`__call__`).
    #[must_use]
    pub fn grid(&self, xs: &[f64], ys: &[f64]) -> Vec<Vec<f64>> {
        xs.iter()
            .map(|&x| ys.iter().map(|&y| self.eval_point(x, y, 0, 0)).collect())
            .collect()
    }
}

/// The method of [`griddata`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridDataMethod {
    /// The value of the nearest data point.
    Nearest,
    /// Linear interpolation on the Delaunay triangulation.
    Linear,
}

/// `scipy.interpolate.griddata(points, values, xi, method, fill_value)` for two-dimensional scattered points. `Linear` gives
/// `fill_value` (NaN by default) outside the convex hull.
///
/// # Errors
/// `ValueError` for points that are not two-dimensional or values that do not match.
pub fn griddata(
    points: &[Vec<f64>],
    values: &[f64],
    xi: &[Vec<f64>],
    method: GridDataMethod,
    fill_value: f64,
) -> Result<Vec<f64>> {
    if points.len() != values.len() || points.iter().chain(xi).any(|p| p.len() != 2) {
        return Err(value_error(
            "points must be two-dimensional and match values",
        ));
    }
    match method {
        GridDataMethod::Nearest => Ok(xi
            .iter()
            .map(|q| {
                let mut best = (f64::INFINITY, 0);
                for (i, p) in points.iter().enumerate() {
                    let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
                    if d < best.0 {
                        best = (d, i);
                    }
                }
                values[best.1]
            })
            .collect()),
        GridDataMethod::Linear => {
            let tri = Delaunay::new(points)?;
            Ok(xi
                .iter()
                .map(|q| {
                    for t in &tri.simplices {
                        let (a, b, c) = (&points[t[0]], &points[t[1]], &points[t[2]]);
                        let det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
                        let l1 =
                            ((b[1] - c[1]) * (q[0] - c[0]) + (c[0] - b[0]) * (q[1] - c[1])) / det;
                        let l2 =
                            ((c[1] - a[1]) * (q[0] - c[0]) + (a[0] - c[0]) * (q[1] - c[1])) / det;
                        let l3 = 1.0 - l1 - l2;
                        let eps = 1e-12;
                        if l1 >= -eps && l2 >= -eps && l3 >= -eps {
                            return l1 * values[t[0]] + l2 * values[t[1]] + l3 * values[t[2]];
                        }
                    }
                    fill_value
                })
                .collect())
        }
    }
}
