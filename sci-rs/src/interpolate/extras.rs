//! Convenience interpolators of `scipy.interpolate`: `InterpolatedUnivariateSpline`, `spalde`, `interpn`, `pchip_interpolate`,
//! `barycentric_interpolate`, `krogh_interpolate`, and the scattered-data interpolators `LinearNDInterpolator` and
//! `NearestNDInterpolator` in two dimensions.

use num_rs::ndarray::NdArray;

use super::cubic::pchip;
use super::fitpack::{Tck, splantider, splder, splev, splint, splrep, sproot};
use super::grid::{GridMethod, RegularGridInterpolator};
use super::interp1d::{BarycentricInterpolator, KroghInterpolator};
use super::scatter::{GridDataMethod, griddata};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.interpolate.InterpolatedUnivariateSpline(x, y, k)`: the interpolating spline of degree `k`.
#[derive(Clone, Debug, PartialEq)]
pub struct InterpolatedUnivariateSpline {
    tck: Tck,
}

impl InterpolatedUnivariateSpline {
    /// Fits the spline.
    ///
    /// # Errors
    /// As [`splrep`].
    pub fn new(x: &[f64], y: &[f64], k: usize) -> Result<Self> {
        Ok(Self {
            tck: splrep(x, y, k, 0.0)?,
        })
    }

    /// The values at `x` (extrapolating).
    ///
    /// # Errors
    /// None for a valid spline.
    pub fn eval(&self, x: &[f64]) -> Result<Vec<f64>> {
        splev(x, &self.tck, 0)
    }

    /// The `nu`-th derivative at `x`.
    ///
    /// # Errors
    /// `ValueError` if `nu` exceeds the degree.
    pub fn eval_nu(&self, x: &[f64], nu: usize) -> Result<Vec<f64>> {
        splev(x, &self.tck, nu)
    }

    /// The spline of the `n`-th derivative.
    ///
    /// # Errors
    /// `ValueError` if `n` exceeds the degree.
    pub fn derivative(&self, n: usize) -> Result<Self> {
        Ok(Self {
            tck: splder(&self.tck, n)?,
        })
    }

    /// The spline of the `n`-fold antiderivative.
    ///
    /// # Errors
    /// As [`splantider`].
    pub fn antiderivative(&self, n: usize) -> Result<Self> {
        Ok(Self {
            tck: splantider(&self.tck, n)?,
        })
    }

    /// The integral from `a` to `b`.
    ///
    /// # Errors
    /// As [`splint`].
    pub fn integral(&self, a: f64, b: f64) -> Result<f64> {
        splint(a, b, &self.tck)
    }

    /// The zeros of a cubic spline.
    ///
    /// # Errors
    /// `ValueError` unless the degree is 3.
    pub fn roots(&self) -> Result<Vec<f64>> {
        sproot(&self.tck)
    }

    /// The distinct knots, the ends of the interval included.
    #[must_use]
    pub fn get_knots(&self) -> Vec<f64> {
        let k = self.tck.k;
        let n = self.tck.t.len() - k - 1;
        let mut t: Vec<f64> = self.tck.t[k..=n].to_vec();
        t.dedup();
        t
    }

    /// The B-spline coefficients.
    #[must_use]
    pub fn get_coeffs(&self) -> Vec<f64> {
        let n = self.tck.t.len() - self.tck.k - 1;
        self.tck.c[..n].to_vec()
    }
}

/// `scipy.interpolate.spalde(x, tck)`: the value and all derivatives (orders `0..=k`) at the point `x`.
///
/// # Errors
/// As [`splev`].
pub fn spalde(x: f64, tck: &Tck) -> Result<Vec<f64>> {
    (0..=tck.k)
        .map(|d| splev(&[x], tck, d).map(|v| v[0]))
        .collect()
}

/// `scipy.interpolate.interpn(points, values, xi, method, bounds_error, fill_value)`.
///
/// # Errors
/// As [`RegularGridInterpolator`].
pub fn interpn(
    points: Vec<Vec<f64>>,
    values: NdArray<f64>,
    xi: &[Vec<f64>],
    method: GridMethod,
    bounds_error: bool,
    fill_value: Option<f64>,
) -> Result<Vec<f64>> {
    RegularGridInterpolator::new(points, values, method, bounds_error, fill_value)?.eval(xi)
}

/// `scipy.interpolate.pchip_interpolate(xi, yi, x, der)`: the PCHIP interpolant (or its `der`-th derivative) at `x`.
///
/// # Errors
/// As [`pchip`].
pub fn pchip_interpolate(xi: &[f64], yi: &[f64], x: &[f64], der: usize) -> Result<Vec<f64>> {
    let p = pchip(xi, yi, None)?;
    Ok(x.iter().map(|&v| p.eval_nu(v, der)).collect())
}

/// `scipy.interpolate.barycentric_interpolate(xi, yi, x)`.
///
/// # Errors
/// As [`BarycentricInterpolator::new`].
pub fn barycentric_interpolate(xi: &[f64], yi: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let b = BarycentricInterpolator::new(xi, yi)?;
    Ok(x.iter().map(|&v| b.eval(v)).collect())
}

/// `scipy.interpolate.krogh_interpolate(xi, yi, x)` (values only).
///
/// # Errors
/// As [`KroghInterpolator::new`].
pub fn krogh_interpolate(xi: &[f64], yi: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let k = KroghInterpolator::new(xi, yi)?;
    Ok(x.iter().map(|&v| k.eval(v)).collect())
}

/// `scipy.interpolate.LinearNDInterpolator(points, values, fill_value)` for two-dimensional points.
#[derive(Clone, Debug)]
pub struct LinearNDInterpolator {
    points: Vec<Vec<f64>>,
    values: Vec<f64>,
    fill_value: f64,
}

impl LinearNDInterpolator {
    /// Stores the data.
    ///
    /// # Errors
    /// `ValueError` for points that are not two-dimensional or values that do not match.
    pub fn new(points: Vec<Vec<f64>>, values: Vec<f64>, fill_value: f64) -> Result<Self> {
        if points.len() != values.len() || points.iter().any(|p| p.len() != 2) {
            return Err(value_error(
                "points must be two-dimensional and match values",
            ));
        }
        Ok(Self {
            points,
            values,
            fill_value,
        })
    }

    /// The interpolated values at `xi`.
    ///
    /// # Errors
    /// As [`griddata`].
    pub fn eval(&self, xi: &[Vec<f64>]) -> Result<Vec<f64>> {
        griddata(
            &self.points,
            &self.values,
            xi,
            GridDataMethod::Linear,
            self.fill_value,
        )
    }
}

/// `scipy.interpolate.NearestNDInterpolator(points, values)` for two-dimensional points.
#[derive(Clone, Debug)]
pub struct NearestNDInterpolator {
    points: Vec<Vec<f64>>,
    values: Vec<f64>,
}

impl NearestNDInterpolator {
    /// Stores the data.
    ///
    /// # Errors
    /// `ValueError` for points that are not two-dimensional or values that do not match.
    pub fn new(points: Vec<Vec<f64>>, values: Vec<f64>) -> Result<Self> {
        if points.len() != values.len() || points.iter().any(|p| p.len() != 2) {
            return Err(value_error(
                "points must be two-dimensional and match values",
            ));
        }
        Ok(Self { points, values })
    }

    /// The value of the nearest data point to each of `xi`.
    ///
    /// # Errors
    /// As [`griddata`].
    pub fn eval(&self, xi: &[Vec<f64>]) -> Result<Vec<f64>> {
        griddata(
            &self.points,
            &self.values,
            xi,
            GridDataMethod::Nearest,
            f64::NAN,
        )
    }
}
