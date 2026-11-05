//! Complex zeros of `erf` and of the Fresnel integrals: `erf_zeros`, `fresnelc_zeros`, `fresnels_zeros`, `fresnel_zeros`.

use std::f64::consts::PI;

use num_core::Complex;

type C = Complex<f64>;

fn c(re: f64, im: f64) -> C {
    Complex::new(re, im)
}

/// `erf(z)` for a complex argument: the Maclaurin series near the origin, the continued fraction of `erfc` elsewhere.
fn cerf(z: C) -> C {
    if z.re < 0.0 {
        return -cerf(-z);
    }
    if z.norm() < 3.0 {
        let z2 = z * z;
        let mut term = z;
        let mut sum = z;
        for n in 1..200 {
            term = -term * z2 / f64::from(n);
            let add = term / f64::from(2 * n + 1);
            sum += add;
            if add.norm() < 1e-18 * sum.norm().max(1e-300) {
                break;
            }
        }
        return sum * (2.0 / PI.sqrt());
    }
    // erfc(z) = exp(-z^2) / (sqrt(pi) z) * 1 / (1 + (1/(2 z^2)) / (1 + (2/(2 z^2)) / (1 + ...)))
    let u = (z * z * 2.0).inv();
    let mut f = c(1.0, 0.0);
    for k in (1..=80).rev() {
        f = c(1.0, 0.0) + u * f64::from(k) / f;
    }
    let erfc = (-(z * z)).exp() / (z * PI.sqrt()) / f;
    c(1.0, 0.0) - erfc
}

fn ccos(z: C) -> C {
    ((z * c(0.0, 1.0)).exp() + (z * c(0.0, -1.0)).exp()) * 0.5
}

fn csin(z: C) -> C {
    ((z * c(0.0, 1.0)).exp() - (z * c(0.0, -1.0)).exp()) / c(0.0, 2.0)
}

fn newton(mut z: C, f: &dyn Fn(C) -> C, df: &dyn Fn(C) -> C) -> C {
    for _ in 0..100 {
        let step = f(z) / df(z);
        z -= step;
        if step.norm() < 1e-15 * z.norm() {
            break;
        }
    }
    z
}

/// `erf_zeros(nt)`: the first `nt` zeros of `erf` in the first quadrant of the complex plane.
#[must_use]
pub fn erf_zeros(nt: usize) -> Vec<Complex<f64>> {
    let sqrt_pi = PI.sqrt();
    (1..=nt)
        .map(|n| {
            // erfc(z) = 1 asymptotically gives z^2 = 2 pi i n - ln(sqrt(pi) z)
            let mut z = c(0.0, 2.0 * PI * n as f64).sqrt();
            for _ in 0..8 {
                z = (c(0.0, 2.0 * PI * n as f64) - (z * sqrt_pi).ln()).sqrt();
            }
            newton(z, &cerf, &|z| (-(z * z)).exp() * (2.0 / sqrt_pi))
        })
        .collect()
}

/// `C(z)` and `S(z)` for a complex argument, through `erf`.
fn cfresnel(z: C) -> (C, C) {
    let k = PI.sqrt() / 2.0;
    let w1 = c(1.0, 1.0) * z * k;
    let w2 = c(1.0, -1.0) * z * k;
    let (e1, e2) = (cerf(w1), cerf(w2));
    let cc = c(0.25, -0.25) * e1 + c(0.25, 0.25) * e2;
    let ss = c(0.25, 0.25) * e1 + c(0.25, -0.25) * e2;
    (cc, ss)
}

/// `fresnelc_zeros(nt)`: the first `nt` complex zeros of the Fresnel cosine integral in the first quadrant.
#[must_use]
pub fn fresnelc_zeros(nt: usize) -> Vec<Complex<f64>> {
    (1..=nt)
        .map(|k| {
            let seed = c((4.0 * k as f64 - 1.0).sqrt(), 0.3);
            newton(seed, &|z| cfresnel(z).0, &|z| ccos(z * z * (PI / 2.0)))
        })
        .collect()
}

/// `fresnels_zeros(nt)`: the first `nt` complex zeros of the Fresnel sine integral in the first quadrant.
#[must_use]
pub fn fresnels_zeros(nt: usize) -> Vec<Complex<f64>> {
    (1..=nt)
        .map(|k| {
            let seed = c((4.0 * k as f64).sqrt(), 0.3);
            newton(seed, &|z| cfresnel(z).1, &|z| csin(z * z * (PI / 2.0)))
        })
        .collect()
}

/// `fresnel_zeros(nt)`: the zeros of the sine and cosine integrals, as `(szo, czo)`.
#[must_use]
pub fn fresnel_zeros(nt: usize) -> (Vec<Complex<f64>>, Vec<Complex<f64>>) {
    (fresnels_zeros(nt), fresnelc_zeros(nt))
}

/// `it2struve0(x)`: `int_x^inf H_0(t) / t dt`, with `H_0` Struve's function. It equals `pi - it2struve0(-x)`.
#[must_use]
pub fn it2struve0(x: f64) -> f64 {
    use crate::integrate::quad_with;
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return PI - it2struve0(-x);
    }
    let integrand = |t: f64| {
        if t == 0.0 {
            2.0 / PI
        } else {
            super::struve(0.0, t) / t
        }
    };
    if x <= 25.0 {
        PI / 2.0 - quad_with(integrand, 0.0, x, 1e-14, 1e-13, 500).value
    } else {
        // H0 = Y0 + (2/pi) sum_k (-1)^(k+1) ((2k-1)!!)^2 / t^(2k+1) (asymptotic); integrate each power of t against 1/t
        let mut series = 0.0;
        let mut coeff = 1.0; // ((2k-1)!!)^2
        let mut prev = f64::INFINITY;
        for k in 0..40 {
            if k > 0 {
                coeff *= f64::from(2 * k - 1).powi(2);
            }
            let term = coeff / (f64::from(2 * k + 1) * x.powi(2 * k + 1));
            if term > prev {
                break;
            }
            prev = term;
            series += if k % 2 == 0 { term } else { -term };
        }
        // the oscillating Bessel part: a sum over periods, then the leading asymptotic term beyond them
        let mut bessel = 0.0;
        let mut a = x;
        for _ in 0..1600 {
            let b = a + 2.0 * PI;
            bessel += quad_with(|t| super::y0(t) / t, a, b, 1e-18, 1e-13, 60).value;
            a = b;
        }
        bessel += tail_bessel(a);
        2.0 / PI * series + bessel
    }
}

/// `int_a^inf Y_0(t) / t dt` for large `a`: `Y_0 ~ sqrt(2 / (pi t)) sin(t - pi/4)`, integrated by repeated parts.
fn tail_bessel(a: f64) -> f64 {
    let phi = -PI / 4.0;
    let mut p = 1.5;
    let mut total = 0.0;
    let mut sign = 1.0;
    let mut mult = 1.0;
    for _ in 0..4 {
        total +=
            sign * mult * (a.powf(-p) * (a + phi).cos() + p * a.powf(-(p + 1.0)) * (a + phi).sin());
        mult *= p * (p + 1.0);
        p += 2.0;
        sign = -sign;
    }
    (2.0 / PI).sqrt() * total
}
