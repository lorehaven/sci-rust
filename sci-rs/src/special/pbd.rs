//! Parabolic cylinder functions: `pbdv`, `pbvv` and their order sequences `pbdv_seq`, `pbvv_seq`.

use std::f64::consts::PI;

use super::gamma::{gamma, rgamma};
use super::hyper::hyp1f1;
use super::more2::hyperu;

/// `D_v(x)` for `x >= 0` and `v < 0` from Tricomi's function.
fn dv_neg(v: f64, x: f64) -> f64 {
    (0.5 * v * std::f64::consts::LN_2 - 0.25 * x * x).exp() * hyperu(-0.5 * v, 0.5, 0.5 * x * x)
}

/// `D_v(x)`, Whittaker's parabolic cylinder function.
fn dv(v: f64, x: f64) -> f64 {
    let pref = (0.5 * v * std::f64::consts::LN_2 - 0.25 * x * x).exp();
    if x == 0.0 {
        return (0.5 * v * std::f64::consts::LN_2).exp() * PI.sqrt() * rgamma(0.5 * (1.0 - v));
    }
    if x > 0.0 {
        if v < 0.0 {
            return dv_neg(v, x);
        }
        // forward recurrence D_{v+1} = x D_v - v D_{v-1} from two orders below zero
        let m = v.floor() + 1.0;
        let nu0 = v - m;
        let (mut prev, mut cur) = (dv_neg(nu0 - 1.0, x), dv_neg(nu0, x));
        let mut k = 0.0;
        while k < m {
            let next = x * cur - (nu0 + k) * prev;
            prev = cur;
            cur = next;
            k += 1.0;
        }
        return cur;
    }
    let z = 0.5 * x * x;
    pref * (PI.sqrt() * rgamma(0.5 * (1.0 - v)) * hyp1f1(-0.5 * v, 0.5, z)
        - (2.0 * PI).sqrt() * x * rgamma(-0.5 * v) * hyp1f1(0.5 * (1.0 - v), 1.5, z))
}

/// `V_v(x)` away from the poles of `Gamma(-v)`.
fn vv_generic(v: f64, x: f64) -> f64 {
    gamma(-v) / PI * (dv(v, -x) - (PI * v).cos() * dv(v, x))
}

/// `V_v(x)`; at the non-negative integers, where `Gamma(-v)` has poles, a Richardson-extrapolated average of the values at `v +- h`.
fn vv(v: f64, x: f64) -> f64 {
    if v >= 0.0 && v == v.round() {
        let avg = |h: f64| 0.5 * (vv_generic(v + h, x) + vv_generic(v - h, x));
        // Richardson extrapolation removes the h^2 term of the symmetric average
        let h = 1e-3;
        return (4.0 * avg(h) - avg(2.0 * h)) / 3.0;
    }
    vv_generic(v, x)
}

/// `pbdv(v, x)`: the parabolic cylinder function `D_v(x)` and its derivative.
#[must_use]
pub fn pbdv(v: f64, x: f64) -> (f64, f64) {
    let d = dv(v, x);
    (d, 0.5 * x * d - dv(v + 1.0, x))
}

/// `pbvv(v, x)`: the parabolic cylinder function `V_v(x)` and its derivative. At non-negative integer `v` the value is the
/// extrapolated average over `v +- h` (the closed form has a pole there).
#[must_use]
pub fn pbvv(v: f64, x: f64) -> (f64, f64) {
    let f = vv(v, x);
    (f, 0.5 * x * f - (v + 1.0) * vv(v + 1.0, x))
}

fn orders(v: f64) -> Option<(usize, f64)> {
    if v < 0.0 || !v.is_finite() {
        return None;
    }
    let n = v.trunc();
    Some((n as usize, v - n))
}

/// `pbdv_seq(v, x)`: `D` and its derivative at the orders `v - floor(v), ..., v` (empty for negative `v`).
#[must_use]
pub fn pbdv_seq(v: f64, x: f64) -> (Vec<f64>, Vec<f64>) {
    let Some((n, v0)) = orders(v) else {
        return (Vec::new(), Vec::new());
    };
    (0..=n).map(|k| pbdv(v0 + k as f64, x)).unzip()
}

/// `pbvv_seq(v, x)`: `V` and its derivative at the orders `v - floor(v), ..., v` (empty for negative `v`).
#[must_use]
pub fn pbvv_seq(v: f64, x: f64) -> (Vec<f64>, Vec<f64>) {
    let Some((n, v0)) = orders(v) else {
        return (Vec::new(), Vec::new());
    };
    (0..=n).map(|k| pbvv(v0 + k as f64, x)).unzip()
}
