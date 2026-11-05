//! Cubic Hermite interpolation: `CubicHermiteSpline`, `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`.

use num_rs::ndarray::NdArray;

use super::ppoly::{Extrapolate, PPoly};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn check_input(x: &[f64], y: &[f64]) -> Result<Vec<f64>> {
    if x.len() < 2 {
        return Err(value_error("`x` must contain at least 2 elements."));
    }
    if x.len() != y.len() {
        return Err(value_error(
            "The length of `y` along `axis`=0 doesn't match the length of `x`",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(value_error("`x` must contain only finite values."));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(value_error("`y` must contain only finite values."));
    }
    let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    if dx.iter().any(|d| *d <= 0.0) {
        return Err(value_error("`x` must be strictly increasing sequence."));
    }
    Ok(dx)
}

/// `scipy.interpolate.CubicHermiteSpline(x, y, dydx)`: the cubic through the points with the given slopes.
///
/// # Errors
/// `ValueError` for bad shapes or a non-increasing `x`.
pub fn cubic_hermite_spline(
    x: &[f64],
    y: &[f64],
    dydx: &[f64],
    extrapolate: Extrapolate,
) -> Result<PPoly> {
    if y.len() != dydx.len() {
        return Err(value_error(
            "The shapes of `y` and `dydx` must be identical.",
        ));
    }
    let dx = check_input(x, y)?;
    let m = dx.len();
    let slope: Vec<f64> = (0..m).map(|i| (y[i + 1] - y[i]) / dx[i]).collect();
    let t: Vec<f64> = (0..m)
        .map(|i| (dydx[i] + dydx[i + 1] - 2.0 * slope[i]) / dx[i])
        .collect();
    let c = vec![
        (0..m).map(|i| t[i] / dx[i]).collect(),
        (0..m)
            .map(|i| (slope[i] - dydx[i]) / dx[i] - t[i])
            .collect(),
        dydx[..m].to_vec(),
        y[..m].to_vec(),
    ];
    PPoly::new(c, x.to_vec(), extrapolate)
}

/// A boundary condition of [`cubic_spline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CubicBc {
    /// The third derivative is continuous at the second and the second-to-last point.
    NotAKnot,
    /// The function and its first two derivatives repeat (both ends).
    Periodic,
    /// The first derivative is zero.
    Clamped,
    /// The second derivative is zero.
    Natural,
    /// The first derivative has this value.
    First(f64),
    /// The second derivative has this value.
    Second(f64),
}

/// `scipy.interpolate.CubicSpline(x, y, bc_type)`.
///
/// # Errors
/// `ValueError` for bad shapes, a non-increasing `x`, `periodic` combined with another condition, or a periodic `y` whose ends differ.
pub fn cubic_spline(
    x: &[f64],
    y: &[f64],
    bc: (CubicBc, CubicBc),
    extrapolate: Option<Extrapolate>,
) -> Result<PPoly> {
    let dx = check_input(x, y)?;
    let n = x.len();
    if (bc.0 == CubicBc::Periodic) != (bc.1 == CubicBc::Periodic) {
        return Err(value_error(
            "'periodic' `bc_type` is defined for both curve ends and cannot be used with other boundary conditions.",
        ));
    }
    if bc.0 == CubicBc::Periodic && (y[0] - y[n - 1]).abs() > 1e-15 + 1e-15 * y[n - 1].abs() {
        return Err(value_error(
            "The first and last `y` point along axis 0 must be identical (within machine precision) when bc_type='periodic'.",
        ));
    }
    let extrapolate = extrapolate.unwrap_or(if bc.0 == CubicBc::Periodic {
        Extrapolate::Periodic
    } else {
        Extrapolate::Yes
    });
    let mut bc = [bc.0, bc.1];
    let slope: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / dx[i]).collect();
    // clamped and natural are first and second derivative conditions with value zero
    for b in &mut bc {
        match *b {
            CubicBc::Clamped => *b = CubicBc::First(0.0),
            CubicBc::Natural => *b = CubicBc::Second(0.0),
            _ => {}
        }
    }
    if n == 2 {
        if matches!(bc[0], CubicBc::NotAKnot | CubicBc::Periodic) {
            bc[0] = CubicBc::First(slope[0]);
        }
        if matches!(bc[1], CubicBc::NotAKnot | CubicBc::Periodic) {
            bc[1] = CubicBc::First(slope[0]);
        }
    }
    let s: Vec<f64> = if n == 3 && bc[0] == CubicBc::NotAKnot && bc[1] == CubicBc::NotAKnot {
        let a = [
            [1.0, 1.0, 0.0],
            [dx[1], 2.0 * (dx[0] + dx[1]), dx[0]],
            [0.0, 1.0, 1.0],
        ];
        let b = [
            2.0 * slope[0],
            3.0 * (dx[0] * slope[1] + dx[1] * slope[0]),
            2.0 * slope[1],
        ];
        let flat: Vec<f64> = a.iter().flatten().copied().collect();
        let am = NdArray::from_vec(flat, &[3, 3])?;
        let bm = NdArray::from_values(b.to_vec());
        crate::linalg::solve(&am, &bm, crate::linalg::AssumeA::General, false, false)?.to_vec()
    } else if n == 3 && bc[0] == CubicBc::Periodic {
        let num: f64 = (0..2).map(|i| slope[i] / dx[i]).sum();
        let den: f64 = (0..2).map(|i| 1.0 / dx[i]).sum();
        vec![num / den; 3]
    } else {
        // banded matrix: ab[0] upper, ab[1] diagonal, ab[2] lower
        let mut ab = vec![vec![0.0; n]; 3];
        let mut b = vec![0.0; n];
        for i in 1..n - 1 {
            ab[1][i] = 2.0 * (dx[i - 1] + dx[i]);
            b[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
        }
        ab[0][2..n].copy_from_slice(&dx[..n - 2]);
        ab[2][..n - 2].copy_from_slice(&dx[1..n - 1]);
        if bc[0] == CubicBc::Periodic {
            periodic_slopes(&dx, &slope, &ab, &b, n)?
        } else {
            match bc[0] {
                CubicBc::NotAKnot => {
                    ab[1][0] = dx[1];
                    ab[0][1] = x[2] - x[0];
                    let d = x[2] - x[0];
                    b[0] = ((dx[0] + 2.0 * d) * dx[1] * slope[0] + dx[0] * dx[0] * slope[1]) / d;
                }
                CubicBc::First(v) => {
                    ab[1][0] = 1.0;
                    ab[0][1] = 0.0;
                    b[0] = v;
                }
                CubicBc::Second(v) => {
                    ab[1][0] = 2.0 * dx[0];
                    ab[0][1] = dx[0];
                    b[0] = -0.5 * v * dx[0] * dx[0] + 3.0 * (y[1] - y[0]);
                }
                _ => {}
            }
            match bc[1] {
                CubicBc::NotAKnot => {
                    ab[1][n - 1] = dx[n - 3];
                    ab[2][n - 2] = x[n - 1] - x[n - 3];
                    let d = x[n - 1] - x[n - 3];
                    b[n - 1] = (dx[n - 2] * dx[n - 2] * slope[n - 3]
                        + (2.0 * d + dx[n - 2]) * dx[n - 3] * slope[n - 2])
                        / d;
                }
                CubicBc::First(v) => {
                    ab[1][n - 1] = 1.0;
                    ab[2][n - 2] = 0.0;
                    b[n - 1] = v;
                }
                CubicBc::Second(v) => {
                    ab[1][n - 1] = 2.0 * dx[n - 2];
                    ab[2][n - 2] = dx[n - 2];
                    b[n - 1] = 0.5 * v * dx[n - 2] * dx[n - 2] + 3.0 * (y[n - 1] - y[n - 2]);
                }
                _ => {}
            }
            solve_tridiagonal(&ab, &b)?
        }
    };
    cubic_hermite_spline(x, y, &s, extrapolate)
}

fn solve_tridiagonal(ab: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>> {
    let n = b.len();
    let flat: Vec<f64> = ab.iter().flatten().copied().collect();
    let abm = NdArray::from_vec(flat, &[3, n])?;
    let bm = NdArray::from_values(b.to_vec());
    Ok(crate::linalg::solve_banded((1, 1), &abm, &bm)?.to_vec())
}

fn periodic_slopes(
    dx: &[f64],
    slope: &[f64],
    ab_full: &[Vec<f64>],
    b_full: &[f64],
    n: usize,
) -> Result<Vec<f64>> {
    // drop the last unknown (it equals the first)
    let mut ab: Vec<Vec<f64>> = ab_full.iter().map(|r| r[..n - 1].to_vec()).collect();
    let mut b: Vec<f64> = b_full[..n - 1].to_vec();
    ab[1][0] = 2.0 * (dx[n - 2] + dx[0]);
    ab[0][1] = dx[n - 2];
    let a_m1_0 = dx[n - 3];
    let a_m1_m2 = dx[n - 2];
    let a_m1_m1 = 2.0 * (dx[n - 2] + dx[n - 3]);
    let a_m2_m1 = dx[n - 4 + usize::from(n < 4)];
    let a_0_m1 = dx[0];
    b[0] = 3.0 * (dx[0] * slope[n - 2] + dx[n - 2] * slope[0]);
    b[n - 2] = 3.0 * (dx[n - 2] * slope[n - 3] + dx[n - 3] * slope[n - 2]);
    let ac: Vec<Vec<f64>> = ab.iter().map(|r| r[..n - 2].to_vec()).collect();
    let b1: Vec<f64> = b[..n - 2].to_vec();
    let mut b2 = vec![0.0; n - 2];
    b2[0] = -a_0_m1;
    b2[n - 3] = -a_m2_m1;
    let s1 = solve_tridiagonal(&ac, &b1)?;
    let s2 = solve_tridiagonal(&ac, &b2)?;
    let s_m1 = (b[n - 2] - a_m1_0 * s1[0] - a_m1_m2 * s1[n - 3])
        / (a_m1_m1 + a_m1_0 * s2[0] + a_m1_m2 * s2[n - 3]);
    let mut s = vec![0.0; n];
    for i in 0..n - 2 {
        s[i] = s1[i] + s_m1 * s2[i];
    }
    s[n - 2] = s_m1;
    s[n - 1] = s[0];
    Ok(s)
}

fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn pchip_edge_case(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    let mask = sign(d) != sign(m0);
    let mask2 = sign(m0) != sign(m1) && d.abs() > 3.0 * m0.abs();
    if mask {
        d = 0.0;
    } else if mask2 {
        d = 3.0 * m0;
    }
    d
}

/// `scipy.interpolate.PchipInterpolator(x, y)`: the monotone piecewise cubic Hermite interpolant (Fritsch-Carlson).
///
/// # Errors
/// `ValueError` for bad shapes or a non-increasing `x`.
pub fn pchip(x: &[f64], y: &[f64], extrapolate: Option<Extrapolate>) -> Result<PPoly> {
    let hk = check_input(x, y)?;
    let n = x.len();
    let mk: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / hk[i]).collect();
    let mut dk = vec![0.0; n];
    if n == 2 {
        dk[0] = mk[0];
        dk[1] = mk[0];
    } else {
        for i in 1..n - 1 {
            let (m0, m1) = (mk[i - 1], mk[i]);
            let condition = sign(m1) != sign(m0) || m1 == 0.0 || m0 == 0.0;
            if !condition {
                let w1 = 2.0 * hk[i] + hk[i - 1];
                let w2 = hk[i] + 2.0 * hk[i - 1];
                let whmean = (w1 / m0 + w2 / m1) / (w1 + w2);
                dk[i] = 1.0 / whmean;
            }
        }
        dk[0] = pchip_edge_case(hk[0], hk[1], mk[0], mk[1]);
        dk[n - 1] = pchip_edge_case(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
    }
    cubic_hermite_spline(x, y, &dk, extrapolate.unwrap_or(Extrapolate::Yes))
}

/// `scipy.interpolate.Akima1DInterpolator(x, y, method)`: Akima's (or the modified "makima") piecewise cubic Hermite interpolant.
///
/// # Errors
/// `ValueError` for bad shapes or a non-increasing `x`.
pub fn akima(
    x: &[f64],
    y: &[f64],
    makima: bool,
    extrapolate: Option<Extrapolate>,
) -> Result<PPoly> {
    let dx = check_input(x, y)?;
    let n = x.len();
    let t: Vec<f64> = if n == 2 {
        vec![(y[1] - y[0]) / dx[0]; 2]
    } else {
        let mut m = vec![0.0; n + 3];
        for i in 0..n - 1 {
            m[i + 2] = (y[i + 1] - y[i]) / dx[i];
        }
        m[1] = 2.0 * m[2] - m[3];
        m[0] = 2.0 * m[1] - m[2];
        m[n + 1] = 2.0 * m[n] - m[n - 1];
        m[n + 2] = 2.0 * m[n + 1] - m[n];
        let mut t: Vec<f64> = (0..n).map(|i| 0.5 * (m[i + 3] + m[i])).collect();
        let dm: Vec<f64> = (0..n + 2).map(|i| (m[i + 1] - m[i]).abs()).collect();
        let (f1, f2): (Vec<f64>, Vec<f64>) = if makima {
            let pm: Vec<f64> = (0..n + 2).map(|i| (m[i + 1] + m[i]).abs()).collect();
            (
                (0..n).map(|i| dm[i + 2] + 0.5 * pm[i + 2]).collect(),
                (0..n).map(|i| dm[i] + 0.5 * pm[i]).collect(),
            )
        } else {
            (
                (0..n).map(|i| dm[i + 2]).collect(),
                (0..n).map(|i| dm[i]).collect(),
            )
        };
        let f12: Vec<f64> = (0..n).map(|i| f1[i] + f2[i]).collect();
        let mmax = f12.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for i in 0..n {
            if f12[i] > 1e-9 * mmax {
                t[i] = m[i + 1] + (f2[i] / f12[i]) * (m[i + 2] - m[i + 1]);
            }
        }
        t
    };
    cubic_hermite_spline(x, y, &t, extrapolate.unwrap_or(Extrapolate::No))
}
