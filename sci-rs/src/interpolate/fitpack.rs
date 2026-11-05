//! The functional interface of FITPACK in `scipy.interpolate`: `splrep` (interpolating, `s = 0`), `splev`, `splint`, `splder`,
//! `splantider` and `sproot`. The smoothing splines (`s > 0`) need FITPACK's knot-placement search and are not ported.

use super::bspline::{BSpline, SplineBc, make_interp_spline};
use super::ppoly::Extrapolate;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A spline as FITPACK holds it: knots, coefficients (padded with zeros to the length of the knots) and the degree.
#[derive(Clone, Debug, PartialEq)]
pub struct Tck {
    /// The knots.
    pub t: Vec<f64>,
    /// The coefficients, `len(t)` of them (the last `k + 1` are padding).
    pub c: Vec<f64>,
    /// The degree.
    pub k: usize,
}

impl Tck {
    fn spline(&self) -> Result<BSpline> {
        let n = self.t.len() - self.k - 1;
        BSpline::new(
            self.t.clone(),
            self.c[..n.min(self.c.len())].to_vec(),
            self.k,
            Extrapolate::Yes,
        )
    }

    fn from_spline(b: &BSpline) -> Self {
        let mut c = b.c.clone();
        c.resize(b.t.len(), 0.0);
        Self {
            t: b.t.clone(),
            c,
            k: b.k,
        }
    }
}

/// `scipy.interpolate.splrep(x, y, k, s=0)`: the interpolating spline of degree `k`.
///
/// # Errors
/// `ValueError` for `s != 0` (the smoothing splines are not ported), `k` outside 1 to 5, unsorted `x` or too few points.
pub fn splrep(x: &[f64], y: &[f64], k: usize, s: f64) -> Result<Tck> {
    if s != 0.0 {
        return Err(value_error(
            "smoothing splines (s > 0) are not supported; use s = 0",
        ));
    }
    if !(1..=5).contains(&k) {
        return Err(value_error("1 <= k <= 5 must hold"));
    }
    if x.len() <= k {
        return Err(value_error("m > k must hold"));
    }
    let b = make_interp_spline(x, y, k, None, (&SplineBc::NotAKnot, &SplineBc::NotAKnot))?;
    Ok(Tck::from_spline(&b))
}

/// `scipy.interpolate.splev(x, tck, der, ext=0)`: the `der`-th derivative at each `x`, extrapolating.
///
/// # Errors
/// `ValueError` for `der > k`.
pub fn splev(x: &[f64], tck: &Tck, der: usize) -> Result<Vec<f64>> {
    if der > tck.k {
        return Err(value_error(format!(
            "0 <= der = {der} <= k = {} must hold",
            tck.k
        )));
    }
    let b = tck.spline()?;
    let b = if der > 0 { b.derivative(der) } else { b };
    Ok(b.eval_all(x))
}

/// `scipy.interpolate.splint(a, b, tck)`: the integral from `a` to `b`.
///
/// # Errors
/// As [`BSpline::integrate`].
pub fn splint(a: f64, b: f64, tck: &Tck) -> Result<f64> {
    tck.spline()?.integrate(a, b, Some(Extrapolate::Yes))
}

/// `scipy.interpolate.splder(tck, n)`: the spline of the `n`-th derivative.
///
/// # Errors
/// `ValueError` for `n > k`.
pub fn splder(tck: &Tck, n: usize) -> Result<Tck> {
    if n > tck.k {
        return Err(value_error(format!(
            "Order of derivative (n = {n}) must be <= order of spline (k = {})",
            tck.k
        )));
    }
    Ok(Tck::from_spline(&tck.spline()?.derivative(n)))
}

/// `scipy.interpolate.splantider(tck, n)`: the spline of the `n`-fold antiderivative.
///
/// # Errors
/// As [`BSpline::new`].
pub fn splantider(tck: &Tck, n: usize) -> Result<Tck> {
    let mut out = Tck::from_spline(&tck.spline()?.antiderivative(n));
    // SciPy pads the antiderivative's coefficients with the last real one, not with zeros
    let real = out.t.len() - out.k - 1;
    if real > 0 {
        let last = out.c[real - 1];
        out.c[real..].fill(last);
    }
    Ok(out)
}

/// `scipy.interpolate.sproot(tck)`: the zeros of a cubic spline within its interval, ascending.
///
/// # Errors
/// `ValueError` unless the degree is 3.
pub fn sproot(tck: &Tck) -> Result<Vec<f64>> {
    if tck.k != 3 {
        return Err(value_error("sproot only works for cubic splines"));
    }
    let b = tck.spline()?;
    let n = tck.t.len() - 4;
    let (lo, hi) = (tck.t[3], tck.t[n]);
    let d1 = b.derivative(1);
    let d2 = b.derivative(2);
    let d3 = b.derivative(3);
    let mut knots: Vec<f64> = tck.t[3..=n].to_vec();
    knots.dedup();
    let mut roots: Vec<f64> = Vec::new();
    for w in knots.windows(2) {
        let (a, e) = (w[0], w[1]);
        // the cubic on [a, e]: p(u) = c0 + c1 u + c2 u^2 + c3 u^3 in u = x - a, evaluated just inside the interval
        let mid = a + 0.5 * (e - a);
        let coeffs = [
            b.eval(mid) - d1.eval(mid) * (mid - a) + d2.eval(mid) / 2.0 * (mid - a).powi(2)
                - d3.eval(mid) / 6.0 * (mid - a).powi(3),
            d1.eval(mid) - d2.eval(mid) * (mid - a) + d3.eval(mid) / 2.0 * (mid - a).powi(2),
            d2.eval(mid) / 2.0 - d3.eval(mid) / 2.0 * (mid - a),
            d3.eval(mid) / 6.0,
        ];
        for u in cubic_real_roots(coeffs, e - a) {
            let x = a + u;
            if x >= lo
                && x <= hi
                && roots
                    .last()
                    .is_none_or(|&r| (x - r).abs() > 1e-12 * (1.0 + x.abs()))
            {
                roots.push(x);
            }
        }
    }
    roots.sort_by(f64::total_cmp);
    Ok(roots)
}

/// The real roots in `[0, width]` of `c0 + c1 u + c2 u^2 + c3 u^3`, by the companion matrix of the polynomial reduced to its true
/// degree.
fn cubic_real_roots(c: [f64; 4], width: f64) -> Vec<f64> {
    let scale = c.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut coeffs: Vec<f64> = c.iter().rev().map(|v| v / scale.max(1e-300)).collect();
    while coeffs.len() > 1 && coeffs[0].abs() < 1e-15 {
        coeffs.remove(0);
    }
    let deg = coeffs.len() - 1;
    if deg == 0 {
        return Vec::new();
    }
    let mut comp = vec![0.0; deg * deg];
    for j in 0..deg {
        comp[j] = -coeffs[j + 1] / coeffs[0];
    }
    for i in 1..deg {
        comp[i * deg + i - 1] = 1.0;
    }
    let Ok(m) = num_rs::ndarray::NdArray::from_vec(comp, &[deg, deg]) else {
        return Vec::new();
    };
    let Ok(ev) = crate::linalg::eigvals(&m) else {
        return Vec::new();
    };
    let tol = 1e-9 * width.max(1e-300);
    ev.to_vec()
        .into_iter()
        .filter(|z| z.im.abs() <= 1e-9 * (1.0 + z.re.abs()))
        .map(|z| z.re)
        .filter(|&u| u >= -tol && u <= width + tol)
        .map(|u| u.clamp(0.0, width))
        .collect()
}
