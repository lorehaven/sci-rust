//! Tensor-product B-spline surfaces of FITPACK: `bisplev`, `BivariateSpline` and `LSQBivariateSpline`.

#![allow(clippy::needless_range_loop)]

use super::bspline::BSpline;
use super::ppoly::Extrapolate;
use super::surfit::surfit;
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

/// The data range as the default `[xb, xe, yb, ye]`.
fn data_box(x: &[f64], y: &[f64], bbox: Option<[f64; 4]>) -> [f64; 4] {
    let fold = |v: &[f64], f: fn(f64, f64) -> f64, init: f64| v.iter().copied().fold(init, f);
    bbox.unwrap_or([
        fold(x, f64::min, f64::INFINITY),
        fold(x, f64::max, f64::NEG_INFINITY),
        fold(y, f64::min, f64::INFINITY),
        fold(y, f64::max, f64::NEG_INFINITY),
    ])
}

/// `scipy.interpolate.bisplrep(x, y, z, w, xb, xe, yb, ye, kx, ky, task, s, eps, tx, ty, nxest, nyest)`: the
/// B-spline representation of a surface through scattered data. `task = 0` computes a smoothing surface (`s` defaults
/// to `m - sqrt(2m)`), `task = -1` a least-squares surface with the given interior knots `tx`, `ty`. Returns the
/// surface (its [`BivariateSpline::ier`] is FITPACK's code).
///
/// # Errors
/// `ValueError` for inconsistent data or options, `task = 1` (SciPy's wrapper does not carry the previous knots),
/// or an entry error of FITPACK.
#[allow(clippy::too_many_arguments)]
pub fn bisplrep(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    w: Option<&[f64]>,
    bbox: Option<[f64; 4]>,
    kx: usize,
    ky: usize,
    task: i32,
    s: Option<f64>,
    eps: f64,
    _tx: Option<&[f64]>,
    _ty: Option<&[f64]>,
    nxest: Option<usize>,
    nyest: Option<usize>,
) -> Result<BivariateSpline> {
    let m = x.len();
    if y.len() != m || z.len() != m {
        return Err(value_error("len(x)==len(y)==len(z) must hold."));
    }
    if w.is_some_and(|w| w.len() != m) {
        return Err(value_error("len(w) is not equal to m"));
    }
    if !(-1..=1).contains(&task) {
        return Err(value_error("task must be -1, 0 or 1"));
    }
    if task != 0 {
        // SciPy 1.18.1: task=-1 fails inside its wrapper ("negative dimensions are not allowed") and task=1 starts
        // from uninitialised knots, so only task=0 is available
        return Err(value_error(
            "only task=0 is supported (task=-1 raises in SciPy 1.18.1 and task=1 needs state it does not carry)",
        ));
    }
    if !((1..=5).contains(&kx) && (1..=5).contains(&ky)) {
        return Err(value_error(
            "Given degree of the spline is not supported. (1<=k<=5)",
        ));
    }
    if m < (kx + 1) * (ky + 1) {
        return Err(value_error("m >= (kx+1)(ky+1) must hold"));
    }
    let bb = data_box(x, y, bbox);
    let weights = w.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
    let mf = m as f64;
    let s = s.unwrap_or(mf - (2.0 * mf).sqrt());
    let (mut nxe, mut nye) = (
        nxest.unwrap_or((kx as f64 + (mf / 2.0).sqrt()) as usize),
        nyest.unwrap_or((ky as f64 + (mf / 2.0).sqrt()) as usize),
    );
    nxe = nxe.max(2 * kx + 3);
    nye = nye.max(2 * ky + 3);
    if task >= 0 && s == 0.0 {
        nxe = (kx as f64 + (3.0 * mf).sqrt()) as usize;
        nye = (ky as f64 + (3.0 * mf).sqrt()) as usize;
    }
    let out = {
        surfit(
            0,
            x,
            y,
            z,
            &weights,
            bb[0],
            bb[1],
            bb[2],
            bb[3],
            kx,
            ky,
            s,
            nxe,
            nye,
            eps,
            0,
            0,
            &[],
            &[],
        )
    };
    if out.ier == 10 {
        return Err(value_error(
            "Error on entry, no approximation returned. The following conditions must hold: xb<=x[i]<=xe, yb<=y[i]<=ye, w[i]>0",
        ));
    }
    Ok(BivariateSpline {
        tx: out.tx,
        ty: out.ty,
        c: out.c,
        kx,
        ky,
        fp: out.fp,
        ier: out.ier,
    })
}

/// `scipy.interpolate.SmoothBivariateSpline`: see [`BivariateSpline::smooth`].
pub type SmoothBivariateSpline = BivariateSpline;

/// `scipy.interpolate.BivariateSpline` and `LSQBivariateSpline`: a tensor-product spline surface.
#[derive(Clone, Debug, PartialEq)]
pub struct BivariateSpline {
    tx: Vec<f64>,
    ty: Vec<f64>,
    c: Vec<f64>,
    kx: usize,
    ky: usize,
    fp: f64,
    ier: i32,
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
            ier: 0,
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
        let bb = bbox.unwrap_or_else(|| {
            // SciPy computes the missing bounds from the data and the zero-padded knot buffers (`_calc_b`, `_calc_e`)
            let nmax = (2 * kx + 2 + tx.len()).max(2 * ky + 2 + ty.len());
            let pad = |k: usize, t: &[f64]| {
                let mut v = vec![0.0; nmax];
                v[k + 1..k + 1 + t.len()].copy_from_slice(t);
                v
            };
            let (px, py) = (pad(kx, tx), pad(ky, ty));
            let lo = |d: &[f64], k: &[f64]| {
                let (v1, v2) = (
                    d.iter().copied().fold(f64::INFINITY, f64::min),
                    k.iter().copied().fold(f64::INFINITY, f64::min),
                );
                if v2 > v1 {
                    return v1;
                }
                let vmax = k.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                v2 - (vmax - v2) / k.len() as f64
            };
            let hi = |d: &[f64], k: &[f64]| {
                let (v1, v2) = (
                    d.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    k.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                );
                if v2 < v1 {
                    return v1;
                }
                let vmin = k.iter().copied().fold(f64::INFINITY, f64::min);
                v2 + (v2 - vmin) / k.len() as f64
            };
            [lo(x, &px), hi(x, &px), lo(y, &py), hi(y, &py)]
        });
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
        let out = surfit(
            -1,
            x,
            y,
            z,
            &weights,
            bb[0],
            bb[1],
            bb[2],
            bb[3],
            kx,
            ky,
            0.0,
            fx.len(),
            fy.len(),
            1e-16,
            fx.len(),
            fy.len(),
            &fx,
            &fy,
        );
        if out.ier == 10 {
            return Err(value_error(
                "Error on entry, no approximation returned (weights must be positive and the data inside the box).",
            ));
        }
        Ok(Self {
            tx: out.tx,
            ty: out.ty,
            c: out.c,
            kx,
            ky,
            fp: out.fp,
            ier: out.ier,
        })
    }

    /// `SmoothBivariateSpline(x, y, z, w=w, bbox=bbox, kx=kx, ky=ky, s=s, eps=eps)`: a smoothing spline surface for
    /// scattered data (FITPACK `surfit`, `iopt = 0`). `s` defaults to the number of points, `eps` to `1e-16` and
    /// `bbox` (`[xb, xe, yb, ye]`) to the data range.
    ///
    /// # Errors
    /// `ValueError` for inconsistent data, negative weights or `s`, `eps` outside `(0, 1)`, fewer points than
    /// `(kx+1)*(ky+1)`, or an entry error of FITPACK (zero weights, points outside the box).
    #[allow(clippy::too_many_arguments)]
    pub fn smooth(
        x: &[f64],
        y: &[f64],
        z: &[f64],
        w: Option<&[f64]>,
        bbox: Option<[f64; 4]>,
        kx: usize,
        ky: usize,
        s: Option<f64>,
        eps: f64,
    ) -> Result<Self> {
        let m = x.len();
        if y.len() != m || z.len() != m {
            return Err(value_error("x, y, and z should have a same length"));
        }
        if w.is_some_and(|w| w.len() != m) {
            return Err(value_error("x, y, z, and w should have a same length"));
        }
        if w.is_some_and(|w| w.iter().any(|&v| v < 0.0 || v.is_nan())) {
            return Err(value_error("w should be positive"));
        }
        if !(eps > 0.0 && eps < 1.0) {
            return Err(value_error("eps should be between (0, 1)"));
        }
        if m < (kx + 1) * (ky + 1) {
            return Err(value_error(
                "The length of x, y and z should be at least (kx+1) * (ky+1)",
            ));
        }
        if s.is_some_and(|s| s.is_nan() || s < 0.0) {
            return Err(value_error("s should be s >= 0.0"));
        }
        let weights = w.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
        let bb = data_box(x, y, bbox);
        let nxest = (kx + 1 + ((m as f64) / 2.0).sqrt() as usize).max(2 * (kx + 1));
        let nyest = (ky + 1 + ((m as f64) / 2.0).sqrt() as usize).max(2 * (ky + 1));
        let out = surfit(
            0,
            x,
            y,
            z,
            &weights,
            bb[0],
            bb[1],
            bb[2],
            bb[3],
            kx,
            ky,
            s.unwrap_or(m as f64),
            nxest,
            nyest,
            eps,
            0,
            0,
            &[],
            &[],
        );
        if out.ier == 10 {
            return Err(value_error(
                "Error on entry, no approximation returned (weights must be positive, the data inside the box).",
            ));
        }
        Ok(Self {
            tx: out.tx,
            ty: out.ty,
            c: out.c,
            kx,
            ky,
            fp: out.fp,
            ier: out.ier,
        })
    }

    /// FITPACK's return code of the fit (`0` normal, `-1` interpolating, `-2` least-squares polynomial, `< -2` rank
    /// deficiency, `1..=5` warnings such as too few knots allowed).
    #[must_use]
    pub fn ier(&self) -> i32 {
        self.ier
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
