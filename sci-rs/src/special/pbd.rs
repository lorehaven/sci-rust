//! Parabolic cylinder functions: `pbdv`, `pbvv` and their order sequences `pbdv_seq`, `pbvv_seq`.

use std::f64::consts::PI;

use num_core::Complex;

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

/// `pbdn_seq(n, z)`: `D_k(z)` and `D_k'(z)` for `k = 0..=max(|n|, 1)` at a complex `z` (as SciPy, the
/// sequence has at least two entries and a negative `n` is read as `|n|`).
///
/// Uses the forward recurrence `D_{k+1} = z D_k - k D_{k-1}`, which is stable in this direction;
/// SciPy's `CPBDN` (1.18.1) starts from `exp(-|z|^2/4)` instead of `exp(-z^2/4)`, so it is wrong off the
/// real axis; the two agree for real `z`, which is what the golden cases cover.
#[must_use]
pub fn pbdn_seq(n: i32, z: Complex<f64>) -> (Vec<Complex<f64>>, Vec<Complex<f64>>) {
    let m = (n.unsigned_abs() as usize).max(1);
    let mut d = Vec::with_capacity(m + 1);
    d.push((-0.25 * z * z).exp());
    d.push(z * d[0]);
    for k in 1..m {
        let next = z * d[k] - d[k - 1] * k as f64;
        d.push(next);
    }
    let mut dp = Vec::with_capacity(m + 1);
    for k in 0..=m {
        let lower = if k == 0 {
            Complex::new(0.0, 0.0)
        } else {
            d[k - 1] * k as f64
        };
        dp.push(-0.5 * z * d[k] + lower);
    }
    (d, dp)
}

/// `pbwa(a, x)`: the parabolic cylinder function `W(a, x)` and its `x`-derivative for `|a|, |x| <= 5`
/// (NaN outside, as SciPy).
#[must_use]
pub fn pbwa(a: f64, x: f64) -> (f64, f64) {
    if !(a.abs() <= 5.0 && x.abs() <= 5.0) {
        return (f64::NAN, f64::NAN);
    }
    let z1 = Complex::new(0.25, 0.5 * a);
    let z3 = Complex::new(0.75, 0.5 * a);
    let (g1, g3) = (gamma_modulus(z1), gamma_modulus(z3));
    // even and odd solutions of y'' + (x^2/4 - a) y = 0 by their Maclaurin series
    let series = |c0: f64, c1: f64| {
        let mut c = vec![c0, c1];
        let (mut y, mut dy) = (0.0, 0.0);
        let mut xp = 1.0; // x^k
        let mut xm = 0.0; // x^(k-1)
        for k in 0..120 {
            if k >= 2 {
                let next = (a * c[k - 2] - if k >= 4 { c[k - 4] / 4.0 } else { 0.0 })
                    / ((k * (k - 1)) as f64);
                c.push(next);
            }
            y += c[k] * xp;
            dy += k as f64 * c[k] * xm;
            xm = xp;
            xp *= x;
        }
        (y, dy)
    };
    let (w1, dw1) = series(1.0, 0.0);
    let (w2, dw2) = series(0.0, 1.0);
    let (p, q) = ((g1 / g3).sqrt(), (2.0 * g3 / g1).sqrt());
    let k = 2.0_f64.powf(-0.75);
    (k * (p * w1 - q * w2), k * (p * dw1 - q * dw2))
}

fn gamma_modulus(z: Complex<f64>) -> f64 {
    super::cgamma::loggamma_complex(z).re.exp()
}
