//! More of `scipy.special`: `agm`, `cbrt`, `exprel`, `kn`, `ndtri_exp`, `owens_t`, `voigt_profile`, `hankel1` and `hankel2` (and
//! their scaled forms) for positive real arguments, the Kelvin function derivatives (`berp`, `beip`, `kerp`, `keip`, `kelvin`),
//! `wrightomega`, `wright_bessel` and the Smirnov distribution `smirnov` and `smirnovi`.

#![allow(clippy::cast_precision_loss)]

use std::f64::consts::PI;

use super::{bei, ber, comb, gammaln, jv, kei, ker, kv, log_ndtr, ndtr, ndtri, psi, wofz, yv};

/// `agm(a, b)`: the arithmetic-geometric mean.
#[must_use]
pub fn agm(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0) {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let sign = if a < 0.0 { -1.0 } else { 1.0 };
    let (mut x, mut y) = (a.abs(), b.abs());
    for _ in 0..64 {
        let (nx, ny) = (0.5 * (x + y), (x * y).sqrt());
        if (nx - ny).abs() <= 2.0 * f64::EPSILON * nx {
            return sign * nx;
        }
        x = nx;
        y = ny;
    }
    sign * x
}

/// `cbrt(x)`.
#[must_use]
pub fn cbrt(x: f64) -> f64 {
    x.cbrt()
}

/// `exprel(x) = (exp(x) - 1) / x`.
#[must_use]
pub fn exprel(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.exp_m1() / x }
}

/// `kn(n, x)`: the modified Bessel function of the second kind of integer order.
#[must_use]
pub fn kn(n: i32, x: f64) -> f64 {
    kv(f64::from(n), x)
}

/// `ndtri_exp(y)`: the inverse of `log_ndtr`.
#[must_use]
pub fn ndtri_exp(y: f64) -> f64 {
    if y.is_nan() || y > 0.0 {
        return f64::NAN;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    if y == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if y > -2.0 {
        return if y > -0.1 {
            -ndtri(-y.exp_m1())
        } else {
            ndtri(y.exp())
        };
    }
    // Newton's method on log_ndtr from the leading asymptotic term
    let mut x = -(-2.0 * y - (-2.0 * y).ln() - (2.0 * PI).ln())
        .max(1.0)
        .sqrt();
    for _ in 0..60 {
        let f = log_ndtr(x) - y;
        let d = (-(x * x) / 2.0 - 0.5 * (2.0 * PI).ln() - log_ndtr(x)).exp();
        let step = f / d;
        x -= step;
        if step.abs() <= 1e-15 * x.abs() {
            break;
        }
    }
    x
}

/// `owens_t(h, a)`: Owen's T function.
#[must_use]
pub fn owens_t(h: f64, a: f64) -> f64 {
    if h.is_nan() || a.is_nan() {
        return f64::NAN;
    }
    if a < 0.0 {
        return -owens_t(h, -a);
    }
    let h = h.abs();
    if a == 0.0 {
        return 0.0;
    }
    if a.is_infinite() {
        return 0.5 * ndtr(-h);
    }
    if a > 1.0 {
        let (ph, pah) = (ndtr(h), ndtr(a * h));
        return 0.5 * (ph + pah) - ph * pah - owens_t(a * h, 1.0 / a);
    }
    let r = crate::integrate::quad_with(
        |x| (-0.5 * h * h * (1.0 + x * x)).exp() / (1.0 + x * x),
        0.0,
        a,
        1e-15,
        1e-14,
        100,
    );
    r.value / (2.0 * PI)
}

/// `voigt_profile(x, sigma, gamma)`: the Voigt profile, a Gaussian of standard deviation `sigma` convolved with a Cauchy
/// distribution of half-width `gamma`.
#[must_use]
pub fn voigt_profile(x: f64, sigma: f64, gamma: f64) -> f64 {
    if x.is_nan() || sigma.is_nan() || gamma.is_nan() {
        return f64::NAN;
    }
    let (sigma, gamma) = (sigma.abs(), gamma.abs());
    if sigma == 0.0 {
        if gamma == 0.0 {
            return if x == 0.0 { f64::INFINITY } else { 0.0 };
        }
        return gamma / PI / (x * x + gamma * gamma);
    }
    if gamma == 0.0 {
        return (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt());
    }
    let s = sigma * 2f64.sqrt();
    wofz(x / s, gamma / s).0 / (sigma * (2.0 * PI).sqrt())
}

/// `hankel1(v, x)` for `x > 0`, as `(re, im)`.
#[must_use]
pub fn hankel1(v: f64, x: f64) -> (f64, f64) {
    (jv(v, x), yv(v, x))
}

/// `hankel2(v, x)` for `x > 0`.
#[must_use]
pub fn hankel2(v: f64, x: f64) -> (f64, f64) {
    (jv(v, x), -yv(v, x))
}

/// `hankel1e(v, x) = hankel1(v, x) exp(-i x)` for `x > 0`.
#[must_use]
pub fn hankel1e(v: f64, x: f64) -> (f64, f64) {
    let (re, im) = hankel1(v, x);
    let (s, c) = x.sin_cos();
    (re * c + im * s, im * c - re * s)
}

/// `hankel2e(v, x) = hankel2(v, x) exp(i x)` for `x > 0`.
#[must_use]
pub fn hankel2e(v: f64, x: f64) -> (f64, f64) {
    let (re, im) = hankel2(v, x);
    let (s, c) = x.sin_cos();
    (re * c - im * s, im * c + re * s)
}

/// The derivatives of the Kelvin series at `x >= 0`: `(ber', bei', sum for ker', sum for kei')`.
fn kelvin_derivative_series(x: f64) -> (f64, f64, f64, f64) {
    let h = x / 2.0;
    let (mut db, mut di, mut dk, mut dkei) = (0.0, 0.0, 0.0, 0.0);
    let mut sign = 1.0;
    let mut p = 1.0; // h^(4k) / ((2k)!)^2
    for k in 0..60 {
        let kf = f64::from(k);
        let q = p * h * h / (2.0 * kf + 1.0).powi(2); // h^(4k+2) / ((2k+1)!)^2
        if k > 0 {
            let t = sign * 4.0 * kf * p / h;
            db += 0.5 * t;
            dk += 0.5 * t * psi(2.0 * kf + 1.0);
        }
        let u = sign * (4.0 * kf + 2.0) * q / h;
        di += 0.5 * u;
        dkei += 0.5 * u * psi(2.0 * kf + 2.0);
        if p.abs() < 1e-20 && q.abs() < 1e-20 && k > 3 {
            break;
        }
        p = q * h * h / (2.0 * kf + 2.0).powi(2);
        sign = -sign;
    }
    (db, di, dk, dkei)
}

/// `berp(x)`.
#[must_use]
pub fn berp(x: f64) -> f64 {
    if x < 0.0 {
        -kelvin_derivative_series(-x).0
    } else if x == 0.0 {
        0.0
    } else {
        kelvin_derivative_series(x).0
    }
}

/// `beip(x)`.
#[must_use]
pub fn beip(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let v = kelvin_derivative_series(x.abs()).1;
    if x < 0.0 { -v } else { v }
}

/// `kerp(x)`, NaN for `x < 0`.
#[must_use]
pub fn kerp(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 2.0 {
        return super::kelvin::kelvin_k_integral(x).2;
    }
    let (db, di, dk, _) = kelvin_derivative_series(x);
    let h = x / 2.0;
    -ber(x) / x - h.ln() * db + PI / 4.0 * di + dk
}

/// `keip(x)`, NaN for `x < 0`.
#[must_use]
pub fn keip(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x >= 2.0 {
        return super::kelvin::kelvin_k_integral(x).3;
    }
    let (db, di, _, dkei) = kelvin_derivative_series(x);
    let h = x / 2.0;
    -bei(x) / x - h.ln() * di - PI / 4.0 * db + dkei
}

/// `kelvin(x)`: `(Be, Ke, Be', Ke')`, each as `(re, im)`.
#[must_use]
pub fn kelvin(x: f64) -> [(f64, f64); 4] {
    [
        (ber(x), bei(x)),
        (ker(x), kei(x)),
        (berp(x), beip(x)),
        (kerp(x), keip(x)),
    ]
}

/// `wrightomega(x)` for real `x`: the solution `w` of `w + ln w = x`.
#[must_use]
pub fn wrightomega(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    // Newton's method on g(v) = exp(v) + v - x with v = ln w: g is convex and increasing, and g(v0) >= 0 for the start below, so
    // the iterates decrease monotonically to the root
    let mut v = if x < 1.0 { x } else { x.ln() };
    for _ in 0..200 {
        let e = v.exp();
        let step = (e + v - x) / (e + 1.0);
        v -= step;
        if step.abs() <= 4.0 * f64::EPSILON * v.abs().max(1e-300) {
            break;
        }
    }
    v.exp()
}

/// `wright_bessel(a, b, x)` for `x >= 0` by its power series `sum x^k / (k! Gamma(a k + b))` (accurate for moderate `x`).
#[must_use]
pub fn wright_bessel(a: f64, b: f64, x: f64) -> f64 {
    if a < 0.0 || b < 0.0 || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    let mut sum = 0.0;
    let mut logfact = 0.0;
    for k in 0..500 {
        let kf = f64::from(k);
        if k > 0 {
            logfact += kf.ln();
        }
        let term = if x == 0.0 {
            if k == 0 { super::rgamma(b) } else { 0.0 }
        } else {
            let mag = (kf * x.abs().ln() - logfact - gammaln(a * kf + b)).exp();
            if x < 0.0 && k % 2 == 1 { -mag } else { mag }
        };
        sum += term;
        if k > 5 && term.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    sum
}

/// `smirnov(n, d)`: the survival function of the one-sided Kolmogorov-Smirnov statistic `D_n^+`.
#[must_use]
pub fn smirnov(n: u32, d: f64) -> f64 {
    if n == 0 || d.is_nan() || !(0.0..=1.0).contains(&d) {
        return f64::NAN;
    }
    if d == 0.0 {
        return 1.0;
    }
    if d == 1.0 {
        return 0.0;
    }
    let nf = f64::from(n);
    let jmax = (nf * (1.0 - d)).floor() as u32;
    let mut total = 0.0;
    for j in 0..=jmax {
        let jf = f64::from(j);
        let t = comb(nf, jf, false)
            * d
            * (d + jf / nf).powf(jf - 1.0)
            * (1.0 - d - jf / nf).powf(nf - jf);
        total += t;
    }
    total.clamp(0.0, 1.0)
}

/// `smirnovi(n, p)`: the inverse of `smirnov` in `d`.
#[must_use]
pub fn smirnovi(n: u32, p: f64) -> f64 {
    if n == 0 || p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 1.0;
    }
    if p == 1.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if smirnov(n, mid) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
