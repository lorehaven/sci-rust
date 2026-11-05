//! Hypergeometric functions (`hyp0f1`, `hyp1f1`, `hyp2f1`), the associated Legendre function `lpmv`, spherical harmonics and the
//! Faddeeva function `wofz`.
//!
//! `hyp2f1` is summed as a power series about 0 up to `x = 1/2`, then continued along the real axis by Taylor steps of the
//! differential equation, each at most half the way to the singularity at 1: no connection formulas, so the integer cases of
//! `c - a - b` need no special care.

#![allow(clippy::many_single_char_names, clippy::cast_precision_loss)]

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::{gamma, iv, jv, rgamma};

fn is_nonpositive_int(v: f64) -> bool {
    v <= 0.0 && v == v.round()
}

/// `0F1(; v; z)`.
#[must_use]
pub fn hyp0f1(v: f64, z: f64) -> f64 {
    if v.is_nan() || z.is_nan() {
        return f64::NAN;
    }
    if is_nonpositive_int(v) {
        return f64::INFINITY;
    }
    if z == 0.0 {
        return 1.0;
    }
    if z.abs() < 1.0 || !z.is_finite() {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 0..200 {
            let k = f64::from(k);
            term *= z / ((v + k) * (k + 1.0));
            sum += term;
            if term.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        return sum;
    }
    let s = (2.0 * z.abs().sqrt()).max(0.0);
    if z > 0.0 {
        gamma(v) * z.powf((1.0 - v) / 2.0) * iv(v - 1.0, s)
    } else {
        gamma(v) * (-z).powf((1.0 - v) / 2.0) * jv(v - 1.0, s)
    }
}

/// `1F1(a; b; x)`, Kummer's confluent hypergeometric function.
#[must_use]
pub fn hyp1f1(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if is_nonpositive_int(b) && !(is_nonpositive_int(a) && a > b) {
        return f64::INFINITY;
    }
    if a == 0.0 || x == 0.0 {
        return 1.0;
    }
    if a == b {
        return x.exp();
    }
    if x < 0.0 && !is_nonpositive_int(a) {
        return x.exp() * hyp1f1(b - a, b, -x);
    }
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 0..200_000 {
        let k = f64::from(k);
        term *= (a + k) * x / ((b + k) * (k + 1.0));
        sum += term;
        if term == 0.0 || (term.abs() < 1e-17 * sum.abs() && k > a.abs() + x.abs()) {
            break;
        }
    }
    sum
}

/// The series of `2F1` about 0 and its derivative, at `0 <= x <= 1/2`.
fn series_at(a: f64, b: f64, c: f64, x: f64) -> (f64, f64) {
    let (mut term, mut f, mut df) = (1.0, 1.0, 0.0);
    for k in 0..100_000 {
        let k = f64::from(k);
        term *= (a + k) * (b + k) / ((c + k) * (k + 1.0)) * x;
        f += term;
        if x != 0.0 {
            df += term * (k + 1.0) / x;
        }
        if term == 0.0 || term.abs() < 1e-17 * f.abs().max(1e-300) && k > 5.0 {
            break;
        }
    }
    (f, df)
}

fn hyp2f1_unit(a: f64, b: f64, c: f64, x: f64) -> f64 {
    let (mut x0, (mut f, mut df)) = (x.min(0.5), series_at(a, b, c, x.min(0.5)));
    let ab = a * b;
    let s = a + b + 1.0;
    while x0 < x {
        let t = (x - x0).min((1.0 - x0) / 2.0);
        let (p0, p1, q0) = (x0 * (1.0 - x0), 1.0 - 2.0 * x0, c - s * x0);
        let mut d = vec![f, df, (ab * f - q0 * df) / (2.0 * p0)];
        for n in 1..300_usize {
            let nf = n as f64;
            let next = -((p1 * nf * (nf + 1.0) + q0 * (nf + 1.0)) * d[n + 1]
                + (-nf * (nf - 1.0) - s * nf - ab) * d[n])
                / (p0 * (nf + 1.0) * (nf + 2.0));
            d.push(next);
            if next.abs() * t.powi(n as i32 + 2) < 1e-18 * f.abs()
                && d[n + 1].abs() * t.powi(n as i32 + 1) < 1e-18 * f.abs()
            {
                break;
            }
        }
        let (mut nf, mut ndf, mut tp) = (0.0, 0.0, 1.0);
        for (n, dn) in d.iter().enumerate() {
            nf += dn * tp;
            if n + 1 < d.len() {
                ndf += (n + 1) as f64 * d[n + 1] * tp;
            }
            tp *= t;
        }
        f = nf;
        df = ndf;
        x0 += t;
    }
    f
}

/// `2F1(a, b; c; x)` for real `x < 1` (`inf` at 1 when the series diverges there; NaN beyond).
#[must_use]
pub fn hyp2f1(a: f64, b: f64, c: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    // a terminating series: sum it directly
    let poly = [a, b]
        .into_iter()
        .filter(|&v| is_nonpositive_int(v))
        .map(|v| -v)
        .reduce(f64::min);
    if let Some(n) = poly {
        if is_nonpositive_int(c) && -c < n {
            return f64::NAN;
        }
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 0..(n as u32) {
            let k = f64::from(k);
            term *= (a + k) * (b + k) / ((c + k) * (k + 1.0)) * x;
            sum += term;
        }
        return sum;
    }
    if is_nonpositive_int(c) {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return if c - a - b > 0.0 {
            gamma(c) * gamma(c - a - b) * rgamma(c - a) * rgamma(c - b)
        } else {
            f64::INFINITY
        };
    }
    if x > 1.0 {
        return f64::NAN;
    }
    if x < 0.0 {
        let y = x / (x - 1.0);
        return (1.0 - x).powf(-a) * hyp2f1_unit(a, c - b, c, y);
    }
    hyp2f1_unit(a, b, c, x)
}

/// The associated Legendre function `P_v^m(x)` of integer order `m` and real degree `v`, with the Condon-Shortley phase, on
/// `-1 <= x <= 1` (NaN outside, or for a non-integer `m`).
#[must_use]
pub fn lpmv(m: f64, v: f64, x: f64) -> f64 {
    if m != m.round() || !(-1.0..=1.0).contains(&x) || v.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if m < 0.0 {
        // P_v^{-m} = (-1)^m Gamma(v-m+1)/Gamma(v+m+1) P_v^m
        let mm = -m;
        let r = lpmv(mm, v, x);
        return if (mm as i64) % 2 == 0 { 1.0 } else { -1.0 } * gamma(v - mm + 1.0)
            / gamma(v + mm + 1.0)
            * r;
    }
    let mi = m as u32;
    if mi == 0 {
        if x == 1.0 {
            return 1.0;
        }
        return hyp2f1(-v, v + 1.0, 1.0, (1.0 - x) / 2.0);
    }
    if x.abs() == 1.0 {
        return 0.0;
    }
    let mut pre = 1.0;
    for k in 0..mi {
        let k = f64::from(k);
        pre *= (-v + k) * (v + 1.0 + k) / (k + 1.0) / 2.0;
    }
    (1.0 - x * x).powf(m / 2.0) * pre * hyp2f1(m - v, v + m + 1.0, m + 1.0, (1.0 - x) / 2.0)
}

/// The spherical harmonic `Y_n^m(theta, phi)` with polar angle `theta` and azimuth `phi`, as (real, imaginary) parts
/// (`sph_harm_y`); zero unless `|m| <= n`.
#[must_use]
pub fn sph_harm_y(n: u32, m: i32, theta: f64, phi: f64) -> (f64, f64) {
    let am = m.unsigned_abs();
    if am > n {
        return (0.0, 0.0);
    }
    let (s, c) = (theta.sin(), theta.cos());
    let mut p = 1.0 / (4.0 * PI).sqrt();
    for k in 1..=am {
        let k = f64::from(k);
        p *= -((2.0 * k + 1.0) / (2.0 * k)).sqrt() * s;
    }
    let mut value = p;
    if n > am {
        let mut prev = p;
        value = (2.0 * f64::from(am) + 3.0).sqrt() * c * p;
        for l in (am + 2)..=n {
            let (lf, mf) = (f64::from(l), f64::from(am));
            let a = ((4.0 * lf * lf - 1.0) / (lf * lf - mf * mf)).sqrt();
            let b = (((lf - 1.0).powi(2) - mf * mf) / (4.0 * (lf - 1.0).powi(2) - 1.0)).sqrt();
            let next = a * (c * value - b * prev);
            prev = value;
            value = next;
        }
    }
    let (sin_m, cos_m) = (f64::from(am) * phi).sin_cos();
    if m >= 0 {
        (value * cos_m, value * sin_m)
    } else {
        let sign = if am.is_multiple_of(2) { 1.0 } else { -1.0 };
        (sign * value * cos_m, -sign * value * sin_m)
    }
}

const WN: usize = 40;

/// Weideman's rational approximation of the Faddeeva function: the scale `L` and the coefficients `a_1..a_N`.
fn weideman() -> &'static (f64, Vec<f64>) {
    static CELL: OnceLock<(f64, Vec<f64>)> = OnceLock::new();
    CELL.get_or_init(|| {
        let m = 2 * WN;
        let m2 = 2 * m;
        let l = (WN as f64 / 2f64.sqrt()).sqrt();
        // f = [0, f(k)] for k = -M+1 .. M-1, theta = k pi / M, t = L tan(theta / 2)
        let mut f = vec![0.0; m2];
        for (i, slot) in f.iter_mut().enumerate().skip(1) {
            let k = i as f64 - m as f64;
            let t = l * (k * PI / m as f64 / 2.0).tan();
            *slot = (-t * t).exp() * (l * l + t * t);
        }
        let shifted: Vec<f64> = (0..m2).map(|i| f[(i + m) % m2]).collect();
        let coef = (1..=WN)
            .map(|j| {
                shifted
                    .iter()
                    .enumerate()
                    .map(|(n, &v)| v * (2.0 * PI * ((j * n) % m2) as f64 / m2 as f64).cos())
                    .sum::<f64>()
                    / m2 as f64
            })
            .collect();
        (l, coef)
    })
}

/// The Faddeeva function `w(z) = exp(-z^2) erfc(-iz)`, as (real, imaginary) parts.
#[must_use]
pub fn wofz(re: f64, im: f64) -> (f64, f64) {
    if re.is_nan() || im.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if im < 0.0 {
        // w(z) = 2 exp(-z^2) - w(-z)
        let (wr, wi) = wofz(-re, -im);
        let e = (im * im - re * re).exp();
        let ang = -2.0 * re * im;
        return (2.0 * e * ang.cos() - wr, 2.0 * e * ang.sin() - wi);
    }
    let r2 = re * re + im * im;
    if r2 > 64.0 {
        // Laplace continued fraction, evaluated backwards
        let (mut tr, mut ti) = (0.0, 0.0);
        for k in (1..=60).rev() {
            let h = f64::from(k) / 2.0;
            // t = h / (z - t)
            let (dr, di) = (re - tr, im - ti);
            let den = dr * dr + di * di;
            tr = h * dr / den;
            ti = -h * di / den;
        }
        let (dr, di) = (re - tr, im - ti);
        let den = dr * dr + di * di;
        let (qr, qi) = (dr / den, -di / den);
        // w = i / sqrt(pi) * q
        let s = 1.0 / PI.sqrt();
        return (-qi * s, qr * s);
    }
    let (l, coef) = weideman();
    // Z = (L + i z) / (L - i z)
    let (nr, ni) = (l - im, re);
    let (dr, di) = (l + im, -re);
    let den = dr * dr + di * di;
    let (zr, zi) = ((nr * dr + ni * di) / den, (ni * dr - nr * di) / den);
    // polynomial by Horner, highest coefficient first
    let (mut pr, mut pi) = (0.0, 0.0);
    for &cj in coef.iter().rev() {
        let (a, b) = (pr * zr - pi * zi + cj, pr * zi + pi * zr);
        pr = a;
        pi = b;
    }
    // w = 2 p / (L - iz)^2 + (1/sqrt(pi)) / (L - iz)
    let d2r = dr * dr - di * di;
    let d2i = 2.0 * dr * di;
    let d2 = d2r * d2r + d2i * d2i;
    let t1r = 2.0 * (pr * d2r + pi * d2i) / d2;
    let t1i = 2.0 * (pi * d2r - pr * d2i) / d2;
    let s = 1.0 / PI.sqrt();
    (t1r + s * dr / den, t1i - s * di / den)
}

/// `sph_harm_y_all(n, m, theta, phi)`: the spherical harmonics `Y_j^k` for `j = 0..=n` and `k = 0..=m` followed by `k = -m..=-1`
/// (zero where `|k| > j`), as `(re, im)`; `theta` is the polar and `phi` the azimuthal angle.
#[must_use]
pub fn sph_harm_y_all(n: u32, m: u32, theta: f64, phi: f64) -> Vec<Vec<(f64, f64)>> {
    let orders: Vec<i32> = (0..=m as i32).chain(-(m as i32)..0).collect();
    (0..=n)
        .map(|j| {
            orders
                .iter()
                .map(|&k| {
                    if k.unsigned_abs() > j {
                        (0.0, 0.0)
                    } else {
                        sph_harm_y(j, k, theta, phi)
                    }
                })
                .collect()
        })
        .collect()
}
