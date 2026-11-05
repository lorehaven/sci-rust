//! The Kelvin functions `ber`, `bei`, `ker`, `kei` and the Struve functions `struve` (`H_v`), `modstruve` (`L_v`), by their power
//! series. The series cancel for large arguments (the Kelvin ones lose about `0.13 x` digits, `struve` about `0.43 x`), so they are
//! accurate to a dozen digits for `x` up to about 8 and degrade beyond.

#![allow(clippy::cast_precision_loss)]

use std::f64::consts::PI;

use super::{gamma, psi};

fn kelvin_series(x: f64) -> (f64, f64, f64, f64) {
    let h = x / 2.0;
    let (mut ber, mut bei, mut ker_s, mut kei_s) = (0.0, 0.0, 0.0, 0.0);
    let mut sign = 1.0;
    let mut p = 1.0; // (h^(4k)) / ((2k)!)^2
    for k in 0..60 {
        let kf = f64::from(k);
        let q = p * h * h / ((2.0 * kf + 1.0).powi(2)); // h^(4k+2) / ((2k+1)!)^2
        ber += sign * p;
        bei += sign * q;
        ker_s += sign * psi(2.0 * kf + 1.0) * p;
        kei_s += sign * psi(2.0 * kf + 2.0) * q;
        let next = q * h * h / ((2.0 * kf + 2.0).powi(2));
        if p.abs() < 1e-18 * ber.abs().max(1e-300)
            && q.abs() < 1e-18 * bei.abs().max(1e-300)
            && k > 2
        {
            break;
        }
        p = next;
        sign = -sign;
    }
    (ber, bei, ker_s, kei_s)
}

/// `ber(x)`.
#[must_use]
pub fn ber(x: f64) -> f64 {
    kelvin_series(x.abs()).0
}

/// `bei(x)`.
#[must_use]
pub fn bei(x: f64) -> f64 {
    kelvin_series(x.abs()).1
}

/// `ker(x)`, NaN for `x < 0`, `inf` at 0.
#[must_use]
pub fn ker(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    let (b, i, k, _) = kelvin_series(x);
    -(x / 2.0).ln() * b + PI / 4.0 * i + k
}

/// `kei(x)`, NaN for `x < 0`, `-pi/4` at 0.
#[must_use]
pub fn kei(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return -PI / 4.0;
    }
    let (b, i, _, k) = kelvin_series(x);
    -(x / 2.0).ln() * i - PI / 4.0 * b + k
}

fn struve_series(v: f64, x: f64, alternate: bool) -> f64 {
    if x == 0.0 {
        return if v > -1.0 { 0.0 } else { f64::INFINITY };
    }
    let h = x / 2.0;
    let mut term = h.powf(v + 1.0) / (gamma(1.5) * gamma(v + 1.5));
    let mut sum = term;
    for k in 0..500 {
        let kf = f64::from(k);
        term *= h * h / ((kf + 1.5) * (kf + v + 1.5));
        if alternate {
            term = -term;
        }
        sum += term;
        if term.abs() < 1e-17 * sum.abs() && k > 3 {
            break;
        }
    }
    sum
}

/// The Struve function `H_v(x)` for `x >= 0`.
#[must_use]
pub fn struve(v: f64, x: f64) -> f64 {
    if x < 0.0 || x.is_nan() || v.is_nan() {
        return f64::NAN;
    }
    struve_series(v, x, true)
}

/// The modified Struve function `L_v(x)` for `x >= 0`.
#[must_use]
pub fn modstruve(v: f64, x: f64) -> f64 {
    if x < 0.0 || x.is_nan() || v.is_nan() {
        return f64::NAN;
    }
    struve_series(v, x, false)
}
