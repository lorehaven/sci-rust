//! Tensor-product B-spline surfaces of FITPACK: `bisplev`, `BivariateSpline` and `LSQBivariateSpline`.

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use super::bspline::BSpline;
use super::ppoly::Extrapolate;
use crate::linalg::lstsq;
use crate::{ErrorKind, NumError, Result};

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

/// The values (or `nu`-th derivatives) of the `n` B-splines of knots `t` and degree `k` at `x`, clamped to the base
/// interval as `fpbisp` does.
fn basis_row(t: &[f64], k: usize, x: f64, nu: usize) -> Vec<f64> {
    let n = t.len() - k - 1;
    let x = x.clamp(t[k], t[n]);
    (0..n)
        .map(|j| {
            let mut c = vec![0.0; n];
            c[j] = 1.0;
            BSpline {
                t: t.to_vec(),
                c,
                k,
                extrapolate: Extrapolate::Yes,
            }
            .eval_nu(x, nu)
        })
        .collect()
}

/// `scipy.interpolate.bisplev(x, y, tck, dx, dy)`: the surface with knots `tx`, `ty`, coefficients `c` (row-major,
/// `x` index first) and degrees `kx`, `ky`, or one of its partial derivatives, at a point.
///
/// # Errors
/// `ValueError` for inconsistent knot and coefficient counts or derivative orders above the degree.
#[allow(clippy::too_many_arguments)]
pub fn bisplev(
    x: f64,
    y: f64,
    tx: &[f64],
    ty: &[f64],
    c: &[f64],
    kx: usize,
    ky: usize,
    dx: usize,
    dy: usize,
) -> Result<f64> {
    if tx.len() < 2 * kx + 2 || ty.len() < 2 * ky + 2 {
        return Err(value_error("Too few knots for the degree."));
    }
    let (nx, ny) = (tx.len() - kx - 1, ty.len() - ky - 1);
    if c.len() < nx * ny {
        return Err(value_error("Too few coefficients."));
    }
    if (dx > 0 && dx >= kx) || (dy > 0 && dy >= ky) {
        return Err(value_error(
            "Order of derivative must be less than the degree.",
        ));
    }
    let bx = basis_row(tx, kx, x, dx);
    let by = basis_row(ty, ky, y, dy);
    let mut s = 0.0;
    for i in 0..nx {
        if bx[i] == 0.0 {
            continue;
        }
        for j in 0..ny {
            s += c[i * ny + j] * bx[i] * by[j];
        }
    }
    Ok(s)
}

/// `scipy.interpolate.BivariateSpline` and `LSQBivariateSpline`: a tensor-product spline surface.
#[derive(Clone, Debug, PartialEq)]
pub struct BivariateSpline {
    tx: Vec<f64>,
    ty: Vec<f64>,
    c: Vec<f64>,
    kx: usize,
    ky: usize,
    fp: f64,
}

/// `scipy.interpolate.LSQBivariateSpline`: see [`BivariateSpline::lsq`].
pub type LsqBivariateSpline = BivariateSpline;

impl BivariateSpline {
    /// A surface from its full knot vectors, coefficients (`x` index first) and degrees.
    ///
    /// # Errors
    /// `ValueError` for inconsistent counts.
    pub fn from_tck(tx: Vec<f64>, ty: Vec<f64>, c: Vec<f64>, kx: usize, ky: usize) -> Result<Self> {
        if tx.len() < 2 * kx + 2
            || ty.len() < 2 * ky + 2
            || c.len() != (tx.len() - kx - 1) * (ty.len() - ky - 1)
        {
            return Err(value_error("Inconsistent knots and coefficients."));
        }
        Ok(Self {
            tx,
            ty,
            c,
            kx,
            ky,
            fp: f64::NAN,
        })
    }

    /// `LSQBivariateSpline(x, y, z, tx, ty, w=w, bbox=bbox, kx=kx, ky=ky)`: the weighted least-squares surface with the
    /// interior knots `tx` and `ty`. `bbox` is `[xb, xe, yb, ye]` (the data range if `None`).
    ///
    /// # Errors
    /// `ValueError` for inconsistent data, knots outside the box, or fewer points than coefficients.
    #[allow(clippy::too_many_arguments)]
    pub fn lsq(
        x: &[f64],
        y: &[f64],
        z: &[f64],
        tx: &[f64],
        ty: &[f64],
        w: Option<&[f64]>,
        bbox: Option<[f64; 4]>,
        kx: usize,
        ky: usize,
    ) -> Result<Self> {
        let m = x.len();
        if y.len() != m || z.len() != m || w.is_some_and(|w| w.len() != m) {
            return Err(value_error("x, y, z and w must have the same length."));
        }
        if !(1..=5).contains(&kx) || !(1..=5).contains(&ky) {
            return Err(value_error("kx and ky must be between 1 and 5."));
        }
        let fold = |v: &[f64], f: fn(f64, f64) -> f64, init: f64| v.iter().copied().fold(init, f);
        let bb = bbox.unwrap_or([
            fold(x, f64::min, f64::INFINITY),
            fold(x, f64::max, f64::NEG_INFINITY),
            fold(y, f64::min, f64::INFINITY),
            fold(y, f64::max, f64::NEG_INFINITY),
        ]);
        let mut fx = vec![bb[0]; kx + 1];
        fx.extend_from_slice(tx);
        fx.extend(std::iter::repeat_n(bb[1], kx + 1));
        let mut fy = vec![bb[2]; ky + 1];
        fy.extend_from_slice(ty);
        fy.extend(std::iter::repeat_n(bb[3], ky + 1));
        if tx.windows(2).any(|v| v[1] < v[0]) || ty.windows(2).any(|v| v[1] < v[0]) {
            return Err(value_error("Interior knots must be sorted."));
        }
        if tx.iter().any(|&v| v <= bb[0] || v >= bb[1])
            || ty.iter().any(|&v| v <= bb[2] || v >= bb[3])
        {
            return Err(value_error(
                "Interior knots must lie inside the bounding box.",
            ));
        }
        if x.iter().any(|&v| v < bb[0] || v > bb[1]) || y.iter().any(|&v| v < bb[2] || v > bb[3]) {
            return Err(value_error(
                "Some data points lie outside the bounding box.",
            ));
        }
        let (nx, ny) = (fx.len() - kx - 1, fy.len() - ky - 1);
        if m < nx * ny {
            return Err(value_error(
                "Not enough data points for the number of coefficients.",
            ));
        }
        let weights = w.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
        let mut a = Vec::with_capacity(m * nx * ny);
        let mut rhs = Vec::with_capacity(m);
        for p in 0..m {
            let bx = basis_row(&fx, kx, x[p], 0);
            let by = basis_row(&fy, ky, y[p], 0);
            for i in 0..nx {
                for j in 0..ny {
                    a.push(weights[p] * bx[i] * by[j]);
                }
            }
            rhs.push(weights[p] * z[p]);
        }
        let sol = lstsq(
            &NdArray::from_vec(a.clone(), &[m, nx * ny])?,
            &NdArray::from_vec(rhs.clone(), &[m])?,
            None,
        )?
        .solution
        .to_vec();
        let mut fp = 0.0;
        for p in 0..m {
            let fit: f64 = a[p * nx * ny..(p + 1) * nx * ny]
                .iter()
                .zip(&sol)
                .map(|(u, v)| u * v)
                .sum();
            fp += (rhs[p] - fit).powi(2);
        }
        Ok(Self {
            tx: fx,
            ty: fy,
            c: sol,
            kx,
            ky,
            fp,
        })
    }

    /// The surface at a point (`__call__`), clamped to the box.
    ///
    /// # Errors
    /// As [`bisplev`].
    pub fn ev(&self, x: f64, y: f64, dx: usize, dy: usize) -> Result<f64> {
        bisplev(x, y, &self.tx, &self.ty, &self.c, self.kx, self.ky, dx, dy)
    }

    /// The integral over `[xa, xb] x [ya, yb]`.
    ///
    /// # Errors
    /// `ValueError` if the surface is inconsistent.
    pub fn integral(&self, xa: f64, xb: f64, ya: f64, yb: f64) -> Result<f64> {
        let (nx, ny) = (self.tx.len() - self.kx - 1, self.ty.len() - self.ky - 1);
        // integrate each direction's basis functions: B_i integrated over [a, b] through the antiderivative
        let int_basis = |t: &[f64], k: usize, n: usize, a: f64, b: f64| -> Result<Vec<f64>> {
            (0..n)
                .map(|j| {
                    let mut c = vec![0.0; n];
                    c[j] = 1.0;
                    BSpline::new(t.to_vec(), c, k, Extrapolate::Yes)?.integrate(
                        a.clamp(t[k], t[n]),
                        b.clamp(t[k], t[n]),
                        Some(Extrapolate::Yes),
                    )
                })
                .collect()
        };
        let ix = int_basis(&self.tx, self.kx, nx, xa, xb)?;
        let iy = int_basis(&self.ty, self.ky, ny, ya, yb)?;
        Ok((0..nx)
            .map(|i| {
                (0..ny)
                    .map(|j| self.c[i * ny + j] * ix[i] * iy[j])
                    .sum::<f64>()
            })
            .sum())
    }

    /// The full knot vectors, boundary knots repeated (`get_knots`).
    #[must_use]
    pub fn get_knots(&self) -> (Vec<f64>, Vec<f64>) {
        (self.tx.clone(), self.ty.clone())
    }

    /// The coefficients (`get_coeffs`).
    #[must_use]
    pub fn get_coeffs(&self) -> Vec<f64> {
        self.c.clone()
    }

    /// The weighted sum of squared residuals (`get_residual`).
    #[must_use]
    pub fn get_residual(&self) -> f64 {
        self.fp
    }
}
