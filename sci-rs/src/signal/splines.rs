//! B-spline signal processing of `scipy.signal`: `cspline1d`, `qspline1d` and their evaluation.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The cubic B-spline centred at 0.
fn cubic(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        2.0 / 3.0 - a * a + 0.5 * a * a * a
    } else if a < 2.0 {
        (2.0 - a).powi(3) / 6.0
    } else {
        0.0
    }
}

/// The quadratic B-spline centred at 0.
fn quadratic(x: f64) -> f64 {
    let a = x.abs();
    if a < 0.5 {
        0.75 - a * a
    } else if a < 1.5 {
        0.5 * (a - 1.5).powi(2)
    } else {
        0.0
    }
}

/// The interpolating spline coefficients for the pole `zi` and gain `gain` (mirror-symmetric boundary conditions).
fn pole_coeff(signal: &[f64], zi: f64, gain: f64) -> Vec<f64> {
    let k = signal.len();
    let mut init = 0.0;
    let mut p = 1.0;
    for &s in signal {
        init += p * s;
        p *= zi;
    }
    let mut yplus = vec![0.0; k];
    yplus[0] = signal[0] + zi * init;
    if k == 1 {
        return vec![zi / (zi - 1.0) * yplus[0]];
    }
    for i in 1..k {
        yplus[i] = signal[i] + zi * yplus[i - 1];
    }
    let mut out = vec![0.0; k];
    out[k - 1] = zi / (zi - 1.0) * yplus[k - 1];
    for i in (0..k - 1).rev() {
        out[i] = zi * (out[i + 1] - yplus[i]);
    }
    out.iter().map(|v| v * gain).collect()
}

fn hc(k: i64, cs: f64, rho: f64, omega: f64) -> f64 {
    if k < 0 {
        return 0.0;
    }
    let kf = k as f64;
    cs / omega.sin() * rho.powf(kf) * (omega * (kf + 1.0)).sin()
}

fn hs(k: i64, cs: f64, rho: f64, omega: f64) -> f64 {
    let c0 = cs * cs * (1.0 + rho * rho)
        / (1.0 - rho * rho)
        / (1.0 - 2.0 * rho * rho * (2.0 * omega).cos() + rho.powi(4));
    let gamma = (1.0 - rho * rho) / (1.0 + rho * rho) / omega.tan();
    let ak = k.abs() as f64;
    c0 * rho.powf(ak) * ((omega * ak).cos() + gamma * (omega * ak).sin())
}

fn smooth_params(lam: f64) -> (f64, f64) {
    let xi = 1.0 - 96.0 * lam + 24.0 * lam * (3.0 + 144.0 * lam).sqrt();
    let omega = (144.0 * lam - 1.0).sqrt().atan2(xi.sqrt());
    let mut rho = (24.0 * lam - 1.0 - xi.sqrt()) / (24.0 * lam);
    rho *= ((48.0 * lam + 24.0 * lam * (3.0 + 144.0 * lam).sqrt()) / xi).sqrt();
    (rho, omega)
}

fn cubic_smooth_coeff(signal: &[f64], lam: f64) -> Result<Vec<f64>> {
    let k = signal.len();
    if k < 3 {
        return Err(value_error("smoothing needs at least three samples"));
    }
    let (rho, omega) = smooth_params(lam);
    let cs = 1.0 - 2.0 * rho * omega.cos() + rho * rho;
    let (a1, a2) = (2.0 * rho * omega.cos(), rho * rho);
    // forward pass
    let mut zi_2 = hc(0, cs, rho, omega) * signal[0];
    let mut zi_1 = hc(0, cs, rho, omega) * signal[0] + hc(1, cs, rho, omega) * signal[1];
    for (i, &s) in signal.iter().enumerate() {
        zi_2 += hc(i as i64 + 1, cs, rho, omega) * s;
        zi_1 += hc(i as i64 + 2, cs, rho, omega) * s;
    }
    let mut yp = vec![0.0; k];
    yp[0] = zi_2;
    yp[1] = zi_1;
    for n in 2..k {
        yp[n] = cs * signal[n] + a1 * yp[n - 1] - a2 * yp[n - 2];
    }
    // backward pass
    let (mut r2, mut r1) = (0.0, 0.0);
    for (i, &s) in signal.iter().rev().enumerate() {
        let i = i as i64;
        r2 += (hs(i, cs, rho, omega) + hs(i + 1, cs, rho, omega)) * s;
        r1 += (hs(i - 1, cs, rho, omega) + hs(i + 2, cs, rho, omega)) * s;
    }
    let mut y = vec![0.0; k];
    y[k - 1] = r2;
    y[k - 2] = r1;
    for n in (0..k.saturating_sub(2)).rev() {
        y[n] = cs * yp[n] + a1 * y[n + 1] - a2 * y[n + 2];
    }
    Ok(y)
}

/// `scipy.signal.cspline1d(signal, lamb)`: the cubic B-spline coefficients of a signal, smoothed when `lamb > 0`.
///
/// # Errors
/// `ValueError` for an empty signal, or fewer than three samples with smoothing.
pub fn cspline1d(signal: &[f64], lamb: f64) -> Result<Vec<f64>> {
    if signal.is_empty() {
        return Err(value_error("the signal must not be empty"));
    }
    if lamb != 0.0 {
        cubic_smooth_coeff(signal, lamb)
    } else {
        Ok(pole_coeff(signal, -2.0 + 3.0_f64.sqrt(), 6.0))
    }
}

/// `scipy.signal.qspline1d(signal, lamb)`: the quadratic B-spline coefficients of a signal.
///
/// # Errors
/// `ValueError` for an empty signal or `lamb != 0` (smoothing quadratic splines are not supported, as in SciPy).
pub fn qspline1d(signal: &[f64], lamb: f64) -> Result<Vec<f64>> {
    if lamb != 0.0 {
        return Err(value_error(
            "Smoothing quadratic splines not supported yet.",
        ));
    }
    if signal.is_empty() {
        return Err(value_error("the signal must not be empty"));
    }
    Ok(pole_coeff(signal, -3.0 + 2.0 * 2.0_f64.sqrt(), 8.0))
}

fn eval_one(cj: &[f64], x: f64, order: usize) -> f64 {
    let n = cj.len() as f64;
    if x < 0.0 {
        return eval_one(cj, -x, order);
    }
    if x > n - 1.0 {
        return eval_one(cj, 2.0 * (n - 1.0) - x, order);
    }
    let (lower, count, basis): (i64, i64, fn(f64) -> f64) = if order == 3 {
        ((x - 2.0).floor() as i64 + 1, 4, cubic)
    } else {
        ((x - 1.5).floor() as i64 + 1, 3, quadratic)
    };
    (0..count)
        .map(|i| {
            let j = lower + i;
            let idx = j.clamp(0, cj.len() as i64 - 1) as usize;
            cj[idx] * basis(x - j as f64)
        })
        .sum()
}

/// `scipy.signal.cspline1d_eval(cj, newx, dx, x0)`: the cubic spline with coefficients `cj` at the points `newx`.
///
/// # Errors
/// `ValueError` for empty coefficients.
pub fn cspline1d_eval(cj: &[f64], newx: &[f64], dx: f64, x0: f64) -> Result<Vec<f64>> {
    if cj.is_empty() {
        return Err(value_error("Spline coefficients 'cj' must not be empty."));
    }
    Ok(newx
        .iter()
        .map(|&x| eval_one(cj, (x - x0) / dx, 3))
        .collect())
}

/// `scipy.signal.qspline1d_eval(cj, newx, dx, x0)`: the quadratic spline with coefficients `cj` at the points `newx`.
///
/// # Errors
/// `ValueError` for empty coefficients.
pub fn qspline1d_eval(cj: &[f64], newx: &[f64], dx: f64, x0: f64) -> Result<Vec<f64>> {
    if cj.is_empty() {
        return Err(value_error("Spline coefficients 'cj' must not be empty."));
    }
    Ok(newx
        .iter()
        .map(|&x| eval_one(cj, (x - x0) / dx, 2))
        .collect())
}
