//! Interpolation on grids and scattered data: `RegularGridInterpolator` and `RBFInterpolator`.

use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The method of [`RegularGridInterpolator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridMethod {
    /// Multilinear.
    Linear,
    /// The nearest grid point.
    Nearest,
}

/// `scipy.interpolate.RegularGridInterpolator`: interpolation on a rectilinear grid of any dimension.
#[derive(Clone, Debug)]
pub struct RegularGridInterpolator {
    grid: Vec<Vec<f64>>,
    values: NdArray<f64>,
    method: GridMethod,
    bounds_error: bool,
    fill_value: Option<f64>,
}

impl RegularGridInterpolator {
    /// Builds the interpolator. `fill_value` of `None` extrapolates.
    ///
    /// # Errors
    /// `ValueError` for grids that are not strictly ascending, or values of the wrong shape.
    pub fn new(
        points: Vec<Vec<f64>>,
        values: NdArray<f64>,
        method: GridMethod,
        bounds_error: bool,
        fill_value: Option<f64>,
    ) -> Result<Self> {
        if values.ndim() != points.len() {
            return Err(value_error(format!(
                "There are {} point arrays, but values has {} dimensions",
                points.len(),
                values.ndim()
            )));
        }
        for (i, g) in points.iter().enumerate() {
            if g.windows(2).any(|w| w[1] <= w[0]) {
                return Err(value_error(format!(
                    "The points in dimension {i} must be strictly ascending"
                )));
            }
            if g.len() != values.shape()[i] {
                return Err(value_error(format!(
                    "There are {} points and {} values in dimension {i}",
                    g.len(),
                    values.shape()[i]
                )));
            }
        }
        Ok(Self {
            grid: points,
            values,
            method,
            bounds_error,
            fill_value,
        })
    }

    fn flat_index(&self, idx: &[usize]) -> usize {
        let shape = self.values.shape();
        idx.iter().zip(shape).fold(0, |acc, (i, n)| acc * n + i)
    }

    /// The interpolated values at the points `xi` (each of the dimension of the grid).
    ///
    /// # Errors
    /// `ValueError` if a point has the wrong dimension or is out of bounds (with `bounds_error`).
    pub fn eval(&self, xi: &[Vec<f64>]) -> Result<Vec<f64>> {
        let d = self.grid.len();
        let data = self.values.to_vec();
        let mut out = Vec::with_capacity(xi.len());
        for p in xi {
            if p.len() != d {
                return Err(value_error(format!(
                    "The requested sample points xi have dimension {}, but this RegularGridInterpolator has dimension {d}",
                    p.len()
                )));
            }
            if self.bounds_error {
                for (i, (v, g)) in p.iter().zip(&self.grid).enumerate() {
                    if *v < g[0] || *v > g[g.len() - 1] {
                        return Err(value_error(format!(
                            "One of the requested xi is out of bounds in dimension {i}"
                        )));
                    }
                }
            }
            let outside = p
                .iter()
                .zip(&self.grid)
                .any(|(v, g)| *v < g[0] || *v > g[g.len() - 1]);
            if p.iter().any(|v| v.is_nan()) {
                out.push(f64::NAN);
                continue;
            }
            if let (true, Some(f)) = (outside, self.fill_value) {
                out.push(f);
                continue;
            }
            let mut idx = Vec::with_capacity(d);
            let mut dist = Vec::with_capacity(d);
            for (v, g) in p.iter().zip(&self.grid) {
                let n = g.len();
                let i = if n < 2 {
                    0
                } else {
                    (g.partition_point(|&q| q < *v).saturating_sub(1)).min(n - 2)
                };
                idx.push(i);
                dist.push(if n < 2 {
                    0.0
                } else {
                    (v - g[i]) / (g[i + 1] - g[i])
                });
            }
            let value = match self.method {
                GridMethod::Nearest => {
                    let nearest: Vec<usize> = idx
                        .iter()
                        .zip(&dist)
                        .map(|(i, y)| if *y <= 0.5 { *i } else { i + 1 })
                        .collect();
                    data[self.flat_index(&nearest)]
                }
                GridMethod::Linear => {
                    let mut total = 0.0;
                    for corner in 0..(1usize << d) {
                        let mut weight = 1.0;
                        let mut at = Vec::with_capacity(d);
                        for dim in 0..d {
                            let bit = (corner >> (d - 1 - dim)) & 1;
                            at.push(idx[dim] + bit);
                            weight *= if bit == 1 { dist[dim] } else { 1.0 - dist[dim] };
                        }
                        total += weight * data[self.flat_index(&at)];
                    }
                    total
                }
            };
            out.push(value);
        }
        Ok(out)
    }
}

/// The kernel of an [`RbfInterpolator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RbfKernel {
    /// `-r`.
    Linear,
    /// `r^2 log r`.
    ThinPlateSpline,
    /// `r^3`.
    Cubic,
    /// `-r^5`.
    Quintic,
    /// `-sqrt(1 + r^2)`.
    Multiquadric,
    /// `1 / sqrt(1 + r^2)`.
    InverseMultiquadric,
    /// `1 / (1 + r^2)`.
    InverseQuadratic,
    /// `exp(-r^2)`.
    Gaussian,
}

impl RbfKernel {
    fn min_degree(self) -> i32 {
        match self {
            RbfKernel::Linear | RbfKernel::Multiquadric => 0,
            RbfKernel::ThinPlateSpline | RbfKernel::Cubic => 1,
            RbfKernel::Quintic => 2,
            _ => -1,
        }
    }

    fn needs_epsilon(self) -> bool {
        !matches!(
            self,
            RbfKernel::Linear | RbfKernel::ThinPlateSpline | RbfKernel::Cubic | RbfKernel::Quintic
        )
    }

    fn apply(self, r: f64) -> f64 {
        match self {
            RbfKernel::Linear => -r,
            RbfKernel::ThinPlateSpline => {
                if r == 0.0 {
                    0.0
                } else {
                    r * r * r.ln()
                }
            }
            RbfKernel::Cubic => r * r * r,
            RbfKernel::Quintic => -(r * r * r * r * r),
            RbfKernel::Multiquadric => -(r * r + 1.0).sqrt(),
            RbfKernel::InverseMultiquadric => 1.0 / (r * r + 1.0).sqrt(),
            RbfKernel::InverseQuadratic => 1.0 / (r * r + 1.0),
            RbfKernel::Gaussian => (-(r * r)).exp(),
        }
    }
}

/// The exponents of the monomials of total degree up to `degree` in `ndim` variables, in SciPy's order.
fn monomial_powers(ndim: usize, degree: usize) -> Vec<Vec<usize>> {
    fn combos(
        n: usize,
        start: usize,
        left: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if left == 0 {
            out.push(cur.clone());
            return;
        }
        for v in start..n {
            cur.push(v);
            combos(n, v, left - 1, cur, out);
            cur.pop();
        }
    }
    let mut result = Vec::new();
    for deg in 0..=degree {
        let mut monos = Vec::new();
        combos(ndim, 0, deg, &mut Vec::new(), &mut monos);
        for mono in monos {
            let mut p = vec![0usize; ndim];
            for var in mono {
                p[var] += 1;
            }
            result.push(p);
        }
    }
    result
}

/// `scipy.interpolate.RBFInterpolator`: radial basis function interpolation of scattered data.
#[derive(Clone, Debug)]
pub struct RbfInterpolator {
    y: Vec<Vec<f64>>,
    kernel: RbfKernel,
    epsilon: f64,
    powers: Vec<Vec<usize>>,
    shift: Vec<f64>,
    scale: Vec<f64>,
    coeffs: Vec<f64>,
}

impl RbfInterpolator {
    /// Fits the interpolant to the values `d` at the points `y`.
    ///
    /// # Errors
    /// `ValueError` for bad shapes, a missing `epsilon`, a negative smoothing; `LinAlgError` for a singular system.
    pub fn new(
        y: &[Vec<f64>],
        d: &[f64],
        kernel: RbfKernel,
        epsilon: Option<f64>,
        degree: Option<i32>,
        smoothing: f64,
    ) -> Result<Self> {
        let n = y.len();
        if n == 0 || d.len() != n {
            return Err(value_error(
                "Expected the first axis of `d` to have length equal to the number of points in `y`.",
            ));
        }
        let ndim = y[0].len();
        if kernel.needs_epsilon() && epsilon.is_none() {
            return Err(value_error(
                "`epsilon` must be specified if `kernel` is not one of {linear, thin_plate_spline, cubic, quintic}.",
            ));
        }
        let epsilon = epsilon.unwrap_or(1.0);
        let min_degree = kernel.min_degree();
        let degree = degree.unwrap_or(min_degree.max(0));
        if degree < -1 {
            return Err(value_error(format!(
                "`degree` must be at least -1, got {degree}"
            )));
        }
        let powers = if degree >= 0 {
            monomial_powers(ndim, degree as usize)
        } else {
            Vec::new()
        };
        let p = powers.len();
        if p > n {
            return Err(value_error(format!(
                "At least {p} data points are required when `degree` is {degree} and the number of dimensions is {ndim}."
            )));
        }
        let mins: Vec<f64> = (0..ndim)
            .map(|j| y.iter().map(|r| r[j]).fold(f64::INFINITY, f64::min))
            .collect();
        let maxs: Vec<f64> = (0..ndim)
            .map(|j| y.iter().map(|r| r[j]).fold(f64::NEG_INFINITY, f64::max))
            .collect();
        let shift: Vec<f64> = (0..ndim).map(|j| (maxs[j] + mins[j]) / 2.0).collect();
        let scale: Vec<f64> = (0..ndim)
            .map(|j| {
                let s = (maxs[j] - mins[j]) / 2.0;
                if s == 0.0 { 1.0 } else { s }
            })
            .collect();
        let size = n + p;
        let mut lhs = vec![0.0; size * size];
        let dist = |a: &[f64], b: &[f64]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(u, v)| (u - v) * (u - v))
                .sum::<f64>()
                .sqrt()
        };
        for i in 0..n {
            for j in 0..n {
                lhs[i * size + j] = kernel.apply(epsilon * dist(&y[i], &y[j]));
            }
            lhs[i * size + i] += smoothing;
        }
        for i in 0..n {
            for (k, pw) in powers.iter().enumerate() {
                let v: f64 = (0..ndim)
                    .map(|j| ((y[i][j] - shift[j]) / scale[j]).powi(pw[j] as i32))
                    .product();
                lhs[i * size + n + k] = v;
                lhs[(n + k) * size + i] = v;
            }
        }
        let mut rhs = d.to_vec();
        rhs.extend(std::iter::repeat_n(0.0, p));
        let a = NdArray::from_vec(lhs, &[size, size])?;
        let b = NdArray::from_values(rhs);
        let coeffs = crate::linalg::solve(&a, &b, crate::linalg::AssumeA::General, false, false)
            .map_err(|_| NumError::new(ErrorKind::LinAlg, "Singular matrix.".to_string()))?
            .to_vec();
        Ok(Self {
            y: y.to_vec(),
            kernel,
            epsilon,
            powers,
            shift,
            scale,
            coeffs,
        })
    }

    /// The interpolant at the points `x`.
    ///
    /// # Errors
    /// `ValueError` if a point has the wrong dimension.
    pub fn eval(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        let ndim = self.y[0].len();
        let n = self.y.len();
        let mut out = Vec::with_capacity(x.len());
        for p in x {
            if p.len() != ndim {
                return Err(value_error(format!(
                    "Expected the second axis of `x` to have length {ndim}."
                )));
            }
            let mut total = 0.0;
            for i in 0..n {
                let r = p
                    .iter()
                    .zip(&self.y[i])
                    .map(|(u, v)| (u - v) * (u - v))
                    .sum::<f64>()
                    .sqrt();
                total += self.kernel.apply(self.epsilon * r) * self.coeffs[i];
            }
            for (k, pw) in self.powers.iter().enumerate() {
                let v: f64 = (0..ndim)
                    .map(|j| ((p[j] - self.shift[j]) / self.scale[j]).powi(pw[j] as i32))
                    .product();
                total += v * self.coeffs[n + k];
            }
            out.push(total);
        }
        Ok(out)
    }
}
