//! `itairy`, `modfresnelp`, `modfresnelm`, `hyperu` and `log_wright_bessel`.

use std::f64::consts::PI;

use num_core::Complex;

use super::{airy, fresnel, gamma, wright_bessel};
use crate::integrate::quad_with;

type C = Complex<f64>;

/// `itairy(x)`: the integrals of the Airy functions `(int_0^x Ai(t) dt, int_0^x Bi(t) dt, int_0^x Ai(-t) dt, int_0^x Bi(-t) dt)`.
/// For a negative `x` the roles swap and the signs flip, as in SciPy.
#[must_use]
pub fn itairy(x: f64) -> (f64, f64, f64, f64) {
    if x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let y = x.abs();
    let integral = |f: &dyn Fn(f64) -> f64| quad_with(f, 0.0, y, 1e-14, 1e-13, 200).value;
    let apt = integral(&|t| airy(t).0);
    let bpt = integral(&|t| airy(t).2);
    let ant = integral(&|t| airy(-t).0);
    let bnt = integral(&|t| airy(-t).2);
    if x >= 0.0 {
        (apt, bpt, ant, bnt)
    } else {
        (-ant, -bnt, -apt, -bpt)
    }
}

/// The modified Fresnel integrals `F_+(x) = int_x^inf exp(i t^2) dt` and `K_+(x) = F_+(x) exp(-i (x^2 + pi/4)) / sqrt(pi)`
/// (for `x >= 0`).
fn modfresnel_plus(x: f64) -> (C, C) {
    let z = x * (2.0 / PI).sqrt();
    let (s, c) = fresnel(z);
    let k = (PI / 2.0).sqrt();
    let f = C {
        re: k * (0.5 - c),
        im: k * (0.5 - s),
    };
    let phase = -(x * x + PI / 4.0);
    let (sn, cs) = phase.sin_cos();
    let kf = C {
        re: (f.re * cs - f.im * sn) / PI.sqrt(),
        im: (f.re * sn + f.im * cs) / PI.sqrt(),
    };
    (f, kf)
}

/// `modfresnelp(x)`: `(F_+(x), K_+(x))` (for `x >= 0`).
#[must_use]
pub fn modfresnelp(x: f64) -> (C, C) {
    modfresnel_plus(x)
}

/// `modfresnelm(x)`: `(F_-(x), K_-(x))`, the complex conjugates of those of [`modfresnelp`] (for `x >= 0`).
#[must_use]
pub fn modfresnelm(x: f64) -> (C, C) {
    let (f, k) = modfresnel_plus(x);
    (
        C {
            re: f.re,
            im: -f.im,
        },
        C {
            re: k.re,
            im: -k.im,
        },
    )
}

/// `hyperu(a, b, x)`: Tricomi's confluent hypergeometric function `U(a, b, x)` for `a > 0` and `x > 0`, from its integral
/// `U = 1 / Gamma(a) int_0^inf exp(-x t) t^(a - 1) (1 + t)^(b - a - 1) dt`.
#[must_use]
pub fn hyperu(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || x <= 0.0 {
        return f64::NAN;
    }
    // for a < 1 the integrand is singular at 0 like t^(a-1): integrate in w = t^a instead, where it is smooth
    let g = |t: f64| (-x * t + (b - a - 1.0) * t.ln_1p()).exp();
    let split = 1.0 / x;
    let (t1, t2) = (split, 40.0 * split.max(1.0));
    let total = if a < 1.0 {
        let f = |w: f64| g(w.powf(1.0 / a)) / a;
        let (w1, w2) = (t1.powf(a), t2.powf(a));
        quad_with(f, 0.0, w1, 1e-15, 1e-13, 400).value
            + quad_with(f, w1, w2, 1e-15, 1e-13, 400).value
            + quad_with(f, w2, f64::INFINITY, 1e-15, 1e-13, 400).value
    } else {
        let f = |t: f64| g(t) * t.powf(a - 1.0);
        quad_with(f, 0.0, t1, 1e-15, 1e-13, 400).value
            + quad_with(f, t1, t2, 1e-15, 1e-13, 400).value
            + quad_with(f, t2, f64::INFINITY, 1e-15, 1e-13, 400).value
    };
    total / gamma(a)
}

/// `log_wright_bessel(a, b, x)`: the logarithm of the Wright generalised Bessel function.
#[must_use]
pub fn log_wright_bessel(a: f64, b: f64, x: f64) -> f64 {
    wright_bessel(a, b, x).ln()
}
