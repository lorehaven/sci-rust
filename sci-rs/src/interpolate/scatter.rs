//! Interpolation of two-dimensional data: `RectBivariateSpline` (interpolating, `s = 0`) on a rectangular grid and `griddata`
//! (`nearest` and `linear`) on scattered points.

#![allow(clippy::needless_range_loop)]

use super::bspline::{BSpline, SplineBc, make_interp_splines};
use super::ppoly::Extrapolate;
use crate::spatial::{Delaunay, KdTree, TriGrid};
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
        // along y for every row of z (one factorisation for all of them), then along x for every coefficient column
        let z_rows: Vec<&[f64]> = z.iter().map(Vec::as_slice).collect();
        let along_y = make_interp_splines(y, &z_rows, ky, None, nb)?;
        let ty = along_y.first().map(|s| s.t.clone()).unwrap_or_default();
        let rows: Vec<&[f64]> = along_y.iter().map(|s| &s.c[..y.len()]).collect();
        let nyc = y.len();
        let cols: Vec<Vec<f64>> = (0..nyc)
            .map(|b| rows.iter().map(|r| r[b]).collect())
            .collect();
        let col_refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let along_x = make_interp_splines(x, &col_refs, kx, None, nb)?;
        let tx = along_x.first().map(|s| s.t.clone()).unwrap_or_default();
        let mut coef = vec![vec![0.0; nyc]; x.len()];
        for (b, s) in along_x.iter().enumerate() {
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

    /// A spline over the knots `t` with room for `n` coefficients, to take basis rows from.
    fn unit(t: &[f64], k: usize, n: usize) -> BSpline {
        BSpline {
            t: t.to_vec(),
            c: vec![0.0; n],
            k,
            extrapolate: Extrapolate::Yes,
        }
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
        let (nx, ny) = (self.coef.len(), self.coef[0].len());
        let xc = xi.clamp(self.x_range.0, self.x_range.1);
        let yc = yi.clamp(self.y_range.0, self.y_range.1);
        let bx = Self::unit(&self.tx, self.kx, nx).basis_row(xc, dx);
        let by = Self::unit(&self.ty, self.ky, ny).basis_row(yc, dy);
        self.combine(&bx, &by)
    }

    /// The sum of `coef[a][b] * bx[a] * by[b]` over the basis functions that are not zero (the others add nothing), in the
    /// order of `a`, then `b`.
    fn combine(&self, bx: &(usize, Vec<f64>), by: &(usize, Vec<f64>)) -> f64 {
        let mut total = 0.0;
        for (i, &vx) in bx.1.iter().enumerate() {
            if vx == 0.0 {
                continue;
            }
            let row = &self.coef[bx.0 + i];
            for (j, &vy) in by.1.iter().enumerate() {
                total += row[by.0 + j] * vx * vy;
            }
        }
        total
    }

    /// The values on the grid of `xs` times `ys` (`__call__`).
    #[must_use]
    pub fn grid(&self, xs: &[f64], ys: &[f64]) -> Vec<Vec<f64>> {
        let (nx, ny) = (self.coef.len(), self.coef[0].len());
        let mut ux = Self::unit(&self.tx, self.kx, nx);
        let mut uy = Self::unit(&self.ty, self.ky, ny);
        // the basis rows of every coordinate once, not once per pair
        let bx: Vec<_> = xs
            .iter()
            .map(|&v| ux.basis_row(v.clamp(self.x_range.0, self.x_range.1), 0))
            .collect();
        let by: Vec<_> = ys
            .iter()
            .map(|&v| uy.basis_row(v.clamp(self.y_range.0, self.y_range.1), 0))
            .collect();
        bx.iter()
            .map(|rx| by.iter().map(|ry| self.combine(rx, ry)).collect())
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
        GridDataMethod::Nearest => {
            // the nearest point by a search of the k-d tree (the lowest index among points at the same distance)
            let tree = KdTree::new(points.to_vec())?;
            Ok(xi
                .iter()
                .map(|q| values[tree.nearest_index(q).unwrap_or(0)])
                .collect())
        }
        GridDataMethod::Linear => {
            let tri = Delaunay::new(points)?;
            let grid = TriGrid::new(points, &tri.simplices);
            Ok(xi
                .iter()
                .map(|q| {
                    for &ti in grid.candidates([q[0], q[1]]) {
                        let t = &tri.simplices[ti as usize];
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
