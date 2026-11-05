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

/// `scipy.signal.symiirorder1(signal, c0, z1, precision)`: the first-order symmetric recursive filter
/// `c0 / ((1 - z1 / z)(1 - z1 z))` with mirror-symmetric boundary conditions.
///
/// # Errors
/// `ValueError` for `|z1| >= 1`, an empty signal, or a signal too short for the boundary sum to converge to `precision`
/// (default 1e-11 when `precision <= 0`, the threshold SciPy's behaviour implies); the boundary sum keeps `ceil(ln precision / ln |z1|)` terms, as SciPy's does.
pub fn symiirorder1(signal: &[f64], c0: f64, z1: f64, precision: f64) -> Result<Vec<f64>> {
    if z1.abs() >= 1.0 {
        return Err(value_error("|z1| must be less than 1.0"));
    }
    let k = signal.len();
    if k == 0 {
        return Err(value_error("the signal must not be empty"));
    }
    let tol = if precision <= 0.0 { 1e-11 } else { precision };
    // the boundary sum is cut after the terms z1^k that exceed `precision`
    let terms = if z1 == 0.0 {
        1
    } else {
        (tol.ln() / z1.abs().ln()).ceil().max(1.0) as usize
    };
    if terms >= k {
        return Err(value_error(
            "Sum to find symmetric boundary conditions did not converge.",
        ));
    }
    let mut p = 1.0;
    let mut sum = 0.0;
    for &s in &signal[..terms] {
        sum += p * s;
        p *= z1;
    }
    let mut yp = vec![0.0; k];
    yp[0] = signal[0] + z1 * sum;
    for n in 1..k {
        yp[n] = signal[n] + z1 * yp[n - 1];
    }
    let mut out = vec![0.0; k];
    out[k - 1] = -c0 / (z1 - 1.0) * yp[k - 1];
    for n in (0..k - 1).rev() {
        out[n] = c0 * yp[n] + z1 * out[n + 1];
    }
    Ok(out)
}

fn symiir_axes(image: &[Vec<f64>], c0: f64, z1: f64, precision: f64) -> Result<Vec<Vec<f64>>> {
    let rows = image.len();
    let cols = image.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 || image.iter().any(|r| r.len() != cols) {
        return Err(value_error(
            "the image must be a non-empty rectangular array",
        ));
    }
    let mut out: Vec<Vec<f64>> = image
        .iter()
        .map(|r| symiirorder1(r, c0, z1, precision))
        .collect::<Result<_>>()?;
    for j in 0..cols {
        let col: Vec<f64> = out.iter().map(|r| r[j]).collect();
        let f = symiirorder1(&col, c0, z1, precision)?;
        for (i, v) in f.into_iter().enumerate() {
            out[i][j] = v;
        }
    }
    Ok(out)
}

/// `scipy.signal.symiirorder2(input, r, omega, precision)`: the second-order symmetric recursive filter
/// `cs / ((1 - 2 r cos(omega) z^-1 + r^2 z^-2)(1 - 2 r cos(omega) z + r^2 z^2))` with mirror-symmetric boundary conditions.
///
/// The boundary sums are evaluated in full (with the signal extended by half-sample symmetry). SciPy cuts them after a number of
/// terms that depends on `precision`; with its default the results agree to about 1e-6, and with a coarse `precision` such as the
/// 1e-6 that `cspline2d` passes the smoothed images differ by up to about 1e-2.
///
/// # Errors
/// `ValueError` for `r >= 1`, fewer than three samples or `omega` a multiple of pi. (SciPy also refuses some signals whose boundary
/// sums it judges not to have converged; the rule is not reproduced.)
pub fn symiirorder2(input: &[f64], r: f64, omega: f64, precision: f64) -> Result<Vec<f64>> {
    if r >= 1.0 {
        return Err(value_error("r must be less than 1.0"));
    }
    let k = input.len();
    if k < 3 || omega.sin() == 0.0 {
        return Err(value_error(
            "the signal needs three samples and omega must not be a multiple of pi",
        ));
    }
    let _ = precision;
    let cs = 1.0 - 2.0 * r * omega.cos() + r * r;
    let (a2, a3) = (2.0 * r * omega.cos(), -r * r);
    let h = |n: i64| hc(n, cs, r, omega);
    // the signal is extended with half-sample symmetry; the geometric weights are summed until they are below rounding
    let terms = if r > 0.0 {
        ((-40.0_f64) / r.ln()).ceil() as usize + 2
    } else {
        2
    };
    let at = |seq: &dyn Fn(usize) -> f64, j: i64| -> f64 {
        let period = 2 * k as i64;
        let m = j.rem_euclid(period);
        let idx = if m < k as i64 { m } else { period - 1 - m };
        seq(idx as usize)
    };
    let fwd = |idx: usize| input[idx];
    let y0 = h(0) * input[0]
        + (1..=terms as i64)
            .map(|j| h(j) * at(&fwd, j - 1))
            .sum::<f64>();
    let ym1: f64 = (0..=terms as i64).map(|j| h(j) * at(&fwd, j)).sum();
    let y1 = cs * input[1] + a2 * y0 + a3 * ym1;
    let mut yf = vec![0.0; k];
    yf[0] = y0;
    yf[1] = y1;
    for n in 2..k {
        yf[n] = cs * input[n] + a2 * yf[n - 1] + a3 * yf[n - 2];
    }
    let rev = |idx: usize| input[k - 1 - idx];
    let (mut z2, mut z1) = (0.0, 0.0);
    for i in 0..=terms as i64 {
        let x = at(&rev, i);
        z2 += (hs(i, cs, r, omega) + hs(i + 1, cs, r, omega)) * x;
        z1 += (hs(i - 1, cs, r, omega) + hs(i + 2, cs, r, omega)) * x;
    }
    let mut out = vec![0.0; k];
    out[k - 1] = z2;
    out[k - 2] = z1;
    for n in (0..k - 2).rev() {
        out[n] = cs * yf[n] + a2 * out[n + 1] + a3 * out[n + 2];
    }
    Ok(out)
}

fn symiir2_axes(image: &[Vec<f64>], r: f64, omega: f64, precision: f64) -> Result<Vec<Vec<f64>>> {
    let rows = image.len();
    let cols = image.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 || image.iter().any(|x| x.len() != cols) {
        return Err(value_error(
            "the image must be a non-empty rectangular array",
        ));
    }
    let mut out: Vec<Vec<f64>> = image
        .iter()
        .map(|x| symiirorder2(x, r, omega, precision))
        .collect::<Result<_>>()?;
    for j in 0..cols {
        let col: Vec<f64> = out.iter().map(|x| x[j]).collect();
        let f = symiirorder2(&col, r, omega, precision)?;
        for (i, v) in f.into_iter().enumerate() {
            out[i][j] = v;
        }
    }
    Ok(out)
}

/// `scipy.signal.cspline2d(image, lamb, precision)`: the cubic spline coefficients of an image, smoothed when `lamb > 1/144`
/// (through [`symiirorder2`], so within about `precision` of SciPy).
///
/// # Errors
/// `ValueError` for an empty or ragged image, or a side too short for the boundary sums to converge.
pub fn cspline2d(image: &[Vec<f64>], lamb: f64, precision: f64) -> Result<Vec<Vec<f64>>> {
    let precision = if (0.0..1.0).contains(&precision) {
        precision
    } else {
        1e-6
    };
    if lamb <= 1.0 / 144.0 {
        let r = -2.0 + 3.0_f64.sqrt();
        return symiir_axes(image, -r * 6.0, r, precision);
    }
    let (rho, omega) = smooth_params(lamb);
    symiir2_axes(image, rho, omega, precision)
}

/// `scipy.signal.spline_filter(Iin, lmbda)`: the cubic spline coefficients of an image smoothed with `lmbda`, followed by the
/// separable filter `[1, 4, 1] / 6` (held in single precision as SciPy does).
///
/// # Errors
/// As [`cspline2d`].
pub fn spline_filter(image: &[Vec<f64>], lmbda: f64) -> Result<Vec<Vec<f64>>> {
    let ck = cspline2d(image, lmbda, -1.0)?;
    let h = [1.0_f32 / 6.0, 4.0_f32 / 6.0, 1.0_f32 / 6.0].map(f64::from);
    super::extras::sepfir2d(&ck, &h, &h)
}

/// `scipy.signal.qspline2d(image, lamb, precision)`: quadratic spline coefficients of an image.
///
/// # Errors
/// `ValueError` for `lamb > 0`, an empty or ragged image, or a side too short for the boundary sums to converge.
pub fn qspline2d(image: &[Vec<f64>], lamb: f64, precision: f64) -> Result<Vec<Vec<f64>>> {
    if lamb > 0.0 {
        return Err(value_error("lambda must be negative or zero"));
    }
    let precision = if (0.0..1.0).contains(&precision) {
        precision
    } else {
        1e-6
    };
    let r = -3.0 + 2.0 * 2.0_f64.sqrt();
    symiir_axes(image, -r * 8.0, r, precision)
}
