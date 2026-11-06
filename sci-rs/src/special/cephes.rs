//! Routines of the Cephes library (S. L. Moshier), as SciPy's `xsf` has them: the Bessel functions of order 0 and 1 and the
//! modified ones with their exponentially scaled forms. They are fixed rational and Chebyshev approximations, a few tens of
//! operations each, where the general-order routines of this crate iterate. The coefficients are in [`super::cephes_tables`],
//! generated from the headers.

#![allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::approx_constant
)]

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI, FRAC_2_SQRT_PI, FRAC_PI_2, FRAC_PI_4, LN_2, PI};

use super::cephes_tables as t;

/// `sqrt(1/pi)`, `sqrt(2/pi)`, `3 pi / 4`, `log(DBL_MAX)` (`cephes/const.h`).
const SQRT1OPI: f64 = 5.641_895_835_477_563e-1;
const SQRT2OPI: f64 = 7.978_845_608_028_654e-1;
const THPIO4: f64 = 2.356_194_490_192_345;
const MAXLOG: f64 = 7.097_827_128_933_84e2;
/// `sqrt(2 pi)`, the machine epsilon `2^-53` and Euler's constant (`cephes/const.h`).
const SQRT2PI: f64 = 2.506_628_274_631_000_5;
const MACHEP: f64 = 1.110_223_024_625_156_5e-16;
const EULER: f64 = 0.577_215_664_901_532_9;

/// The polynomial with the coefficients `c` (highest degree first) at `x`.
fn polevl(x: f64, c: &[f64]) -> f64 {
    c[1..].iter().fold(c[0], |ans, &v| ans * x + v)
}

/// As [`polevl`] for a polynomial whose leading coefficient is one and is not in `c`.
fn p1evl(x: f64, c: &[f64]) -> f64 {
    c[1..].iter().fold(x + c[0], |ans, &v| ans * x + v)
}

/// The Chebyshev series with the coefficients `c` at `x`.
fn chbevl(x: f64, c: &[f64]) -> f64 {
    let (mut b0, mut b1, mut b2) = (c[0], 0.0, 0.0);
    for &v in &c[1..] {
        b2 = b1;
        b1 = b0;
        b0 = x * b1 - b2 + v;
    }
    0.5 * (b0 - b2)
}

/// `j0(x)`: the Bessel function of the first kind of order 0.
pub(super) fn j0(x: f64) -> f64 {
    let x = x.abs();
    if x <= 5.0 {
        if x < 3e-8 {
            return 1.0;
        }
        let z = x * x;
        if x < 1.0e-5 {
            return 1.0 - z / 4.0;
        }
        let p = (z - t::J0_DR1) * (z - t::J0_DR2);
        return p * polevl(z, &t::J0_RP) / p1evl(z, &t::J0_RQ);
    }
    let w = 5.0 / x;
    let q = 25.0 / (x * x);
    let p = polevl(q, &t::J0_PP) / polevl(q, &t::J0_PQ);
    let q = polevl(q, &t::J0_QP) / p1evl(q, &t::J0_QQ);
    if x < 10.0 {
        let xn = x - FRAC_PI_4;
        let p = p * xn.cos() - w * q * xn.sin();
        return p * SQRT2OPI / x.sqrt();
    }
    let p = (p + w * q) * x.cos() + (p - w * q) * x.sin();
    p * SQRT1OPI / x.sqrt()
}

/// `y0(x)`: the Bessel function of the second kind of order 0.
pub(super) fn y0(x: f64) -> f64 {
    if x <= 5.0 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        if x < 0.0 {
            return f64::NAN;
        }
        if x < 3e-8 {
            return t::J0_YP[7] / t::J0_YQ[6] + FRAC_2_PI * x.ln();
        }
        let z = x * x;
        let w = polevl(z, &t::J0_YP) / p1evl(z, &t::J0_YQ);
        return w + FRAC_2_PI * x.ln() * j0(x);
    }
    let w = 5.0 / x;
    let z = 25.0 / (x * x);
    let p = polevl(z, &t::J0_PP) / polevl(z, &t::J0_PQ);
    let q = polevl(z, &t::J0_QP) / p1evl(z, &t::J0_QQ);
    if x < 10.0 {
        let xn = x - FRAC_PI_4;
        let p = p * xn.sin() + w * q * xn.cos();
        return p * SQRT2OPI / x.sqrt();
    }
    let p = (w * q - p) * x.cos() + (p + w * q) * x.sin();
    p * SQRT1OPI / x.sqrt()
}

/// `j1(x)`: the Bessel function of the first kind of order 1.
pub(super) fn j1(x: f64) -> f64 {
    if x < 0.0 {
        return -j1(-x);
    }
    if x < t::SQRT_EPS {
        return 0.5 * x;
    }
    if x <= 5.0 {
        let z = x * x;
        let w = polevl(z, &t::J1_RP) / p1evl(z, &t::J1_RQ);
        return w * x * (z - t::J1_Z1) * (z - t::J1_Z2);
    }
    let w = 5.0 / x;
    let z = w * w;
    let p = polevl(z, &t::J1_PP) / polevl(z, &t::J1_PQ);
    let q = polevl(z, &t::J1_QP) / p1evl(z, &t::J1_QQ);
    if x < 10.0 {
        let xn = x - THPIO4;
        let p = p * xn.cos() - w * q * xn.sin();
        return p * SQRT2OPI / x.sqrt();
    }
    let a = FRAC_1_SQRT_2 * (w * q - p);
    let b = FRAC_1_SQRT_2 * (p + w * q);
    (a * x.cos() + b * x.sin()) * SQRT2OPI / x.sqrt()
}

/// `y1(x)`: the Bessel function of the second kind of order 1.
pub(super) fn y1(x: f64) -> f64 {
    if x <= 5.0 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        if x <= 0.0 {
            return f64::NAN;
        }
        let z = x * x;
        let w = x * (polevl(z, &t::J1_YP) / p1evl(z, &t::J1_YQ));
        return w + FRAC_2_PI * (j1(x) * x.ln() - 1.0 / x);
    }
    let w = 5.0 / x;
    let z = w * w;
    let p = polevl(z, &t::J1_PP) / polevl(z, &t::J1_PQ);
    let q = polevl(z, &t::J1_QP) / p1evl(z, &t::J1_QQ);
    if x < 10.0 {
        let xn = x - THPIO4;
        let p = p * xn.sin() + w * q * xn.cos();
        return p * SQRT2OPI / x.sqrt();
    }
    let p = (w * q - p) * x.sin() - (p + w * q) * x.cos();
    p * SQRT1OPI / x.sqrt()
}

/// `i0(x)`: the modified Bessel function of the first kind of order 0.
pub(super) fn i0(x: f64) -> f64 {
    let x = x.abs();
    if x <= 8.0 {
        return x.exp() * chbevl(x / 2.0 - 2.0, &t::I0_A);
    }
    if x > MAXLOG {
        let e = (x / 2.0).exp();
        return e * chbevl(32.0 / x - 2.0, &t::I0_B) / x.sqrt() * e;
    }
    x.exp() * chbevl(32.0 / x - 2.0, &t::I0_B) / x.sqrt()
}

/// `i0e(x) = exp(-|x|) i0(x)`.
pub(super) fn i0e(x: f64) -> f64 {
    let x = x.abs();
    if x <= 8.0 {
        return chbevl(x / 2.0 - 2.0, &t::I0_A);
    }
    chbevl(32.0 / x - 2.0, &t::I0_B) / x.sqrt()
}

/// `i1(x)`: the modified Bessel function of the first kind of order 1.
pub(super) fn i1(x: f64) -> f64 {
    let mut z = x.abs();
    if z <= 8.0 {
        z = chbevl(z / 2.0 - 2.0, &t::I1_A) * z * z.exp();
    } else if z > MAXLOG {
        let e = (z / 2.0).exp();
        z = e * chbevl(32.0 / z - 2.0, &t::I1_B) / z.sqrt() * e;
    } else {
        z = z.exp() * chbevl(32.0 / z - 2.0, &t::I1_B) / z.sqrt();
    }
    if x < 0.0 { -z } else { z }
}

/// `i1e(x) = exp(-|x|) i1(x)`.
pub(super) fn i1e(x: f64) -> f64 {
    let mut z = x.abs();
    if z <= 8.0 {
        z = chbevl(z / 2.0 - 2.0, &t::I1_A) * z;
    } else {
        z = chbevl(32.0 / z - 2.0, &t::I1_B) / z.sqrt();
    }
    if x < 0.0 { -z } else { z }
}

/// `k0(x)`: the modified Bessel function of the second kind of order 0.
pub(super) fn k0(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x <= 2.0 {
        return chbevl(x * x - 2.0, &t::K0_A) - (0.5 * x).ln() * i0(x);
    }
    (-x).exp() * chbevl(8.0 / x - 2.0, &t::K0_B) / x.sqrt()
}

/// `k0e(x) = exp(x) k0(x)`.
pub(super) fn k0e(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x <= 2.0 {
        let y = chbevl(x * x - 2.0, &t::K0_A) - (0.5 * x).ln() * i0(x);
        return y * x.exp();
    }
    chbevl(8.0 / x - 2.0, &t::K0_B) / x.sqrt()
}

/// `k1(x)`: the modified Bessel function of the second kind of order 1.
pub(super) fn k1(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x <= 2.0 {
        return (0.5 * x).ln() * i1(x) + chbevl(x * x - 2.0, &t::K1_A) / x;
    }
    (-x).exp() * chbevl(8.0 / x - 2.0, &t::K1_B) / x.sqrt()
}

/// `k1e(x) = exp(x) k1(x)`.
pub(super) fn k1e(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x <= 2.0 {
        let y = (0.5 * x).ln() * i1(x) + chbevl(x * x - 2.0, &t::K1_A) / x;
        return y * x.exp();
    }
    chbevl(8.0 / x - 2.0, &t::K1_B) / x.sqrt()
}

/// `ndtri(y)`: the argument at which the normal distribution function has the value `y`.
pub(super) fn ndtri(y0: f64) -> f64 {
    /// `exp(-2)`
    const EXPM2: f64 = 0.135_335_283_236_612_69;
    if y0 == 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 == 1.0 {
        return f64::INFINITY;
    }
    if y0 < 0.0 || y0 > 1.0 {
        return f64::NAN;
    }
    let (mut y, mut upper) = (y0, true);
    if y > 1.0 - EXPM2 {
        y = 1.0 - y;
        upper = false;
    }
    if y > EXPM2 {
        y -= 0.5;
        let y2 = y * y;
        let x = y + y * (y2 * polevl(y2, &t::NDTRI_P0) / p1evl(y2, &t::NDTRI_Q0));
        return x * SQRT2PI;
    }
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &t::NDTRI_P1) / p1evl(z, &t::NDTRI_Q1)
    } else {
        z * polevl(z, &t::NDTRI_P2) / p1evl(z, &t::NDTRI_Q2)
    };
    let x = x0 - x1;
    if upper { -x } else { x }
}

/// `erfinv(y)`: the inverse of the error function.
pub(super) fn erfinv(y: f64) -> f64 {
    if -1e-7 < y && y < 1e-7 {
        return y / FRAC_2_SQRT_PI;
    }
    if y.abs() >= 0.5 && y.abs() < 1.0 {
        // `1 - |y|` is exact here, where `0.5 * (y + 1)` would round the small tail probability away (Cephes does that, and
        // loses digits near 1; SciPy's `erfinv` is Boost's, accurate there)
        return y.signum() * erfcinv(1.0 - y.abs());
    }
    if -1.0 < y && y < 1.0 {
        // `0.5 * (y + 1)` rounds the low digits of a small `y` away, so the Cephes value is polished by a Halley step
        let x = ndtri(0.5 * (y + 1.0)) * FRAC_1_SQRT_2;
        if y.abs() >= 0.05 {
            return x;
        }
        let f = super::erf::erf(x) - y;
        x - f / (FRAC_2_SQRT_PI * (-x * x).exp() + x * f)
    } else if y == -1.0 {
        f64::NEG_INFINITY
    } else if y == 1.0 {
        f64::INFINITY
    } else if y.is_nan() {
        y
    } else {
        f64::NAN
    }
}

/// `erfcinv(y)`: the inverse of the complementary error function.
pub(super) fn erfcinv(y: f64) -> f64 {
    if 0.0 < y && y < 2.0 {
        if y < 2.0 * f64::MIN_POSITIVE {
            return -super::extras::ndtri_exp(y.ln() - LN_2) * FRAC_1_SQRT_2;
        }
        -ndtri(0.5 * y) * FRAC_1_SQRT_2
    } else if y == 0.0 {
        f64::INFINITY
    } else if y == 2.0 {
        f64::NEG_INFINITY
    } else if y.is_nan() {
        y
    } else {
        f64::NAN
    }
}

/// `psi(x)`: the digamma function.
pub(super) fn psi(mut x: f64) -> f64 {
    /// `1569415565 / 2^30` and `(381566830 / 2^30) / 2^30`: the positive root of psi in parts
    const ROOT1: f64 = 1_569_415_565.0 / 1_073_741_824.0;
    const ROOT2: f64 = (381_566_830.0 / 1_073_741_824.0) / 1_073_741_824.0;
    const Y: f64 = 0.995_581_626_892_089_84_f32 as f64;
    let mut y = 0.0;
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY.copysign(-x);
    }
    if x < 0.0 {
        let r = x - x.trunc();
        if r == 0.0 {
            return f64::NAN;
        }
        y = -PI / (PI * r).tan();
        x = 1.0 - x;
    }
    if x <= 10.0 && x == x.floor() {
        let n = x as i32;
        for i in 1..n {
            y += 1.0 / f64::from(i);
        }
        return y - EULER;
    }
    if x < 1.0 {
        y -= 1.0 / x;
        x += 1.0;
    } else if x < 10.0 {
        while x > 2.0 {
            x -= 1.0;
            y += 1.0 / x;
        }
    }
    if (1.0..=2.0).contains(&x) {
        let mut g = x - ROOT1;
        g -= ROOT2;
        g -= t::PSI_ROOT3;
        let r = polevl(x - 1.0, &t::PSI_P) / polevl(x - 1.0, &t::PSI_Q);
        return y + (g * Y + g * r);
    }
    let asy = if x < 1.0e17 {
        let z = 1.0 / (x * x);
        z * polevl(z, &t::PSI_A)
    } else {
        0.0
    };
    y + (x.ln() - 0.5 / x - asy)
}

/// `ellpk(x)`: the complete elliptic integral of the first kind of the complementary parameter `x`, `K(1 - x)`.
pub(super) fn ellpk(x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x > 1.0 {
        if x.is_infinite() {
            return 0.0;
        }
        return ellpk(1.0 / x) / x.sqrt();
    }
    if x > MACHEP {
        polevl(x, &t::ELLPK_P) - x.ln() * polevl(x, &t::ELLPK_Q)
    } else if x == 0.0 {
        f64::INFINITY
    } else {
        t::ELLPK_C1 - 0.5 * x.ln()
    }
}

/// `ellpe(x)`: the complete elliptic integral of the second kind of the parameter `x`, `E(x)`.
pub(super) fn ellpe(x: f64) -> f64 {
    let x = 1.0 - x;
    if x <= 0.0 {
        return if x == 0.0 { 1.0 } else { f64::NAN };
    }
    if x > 1.0 {
        return ellpe(1.0 - 1.0 / x) * x.sqrt();
    }
    polevl(x, &t::ELLPE_P) - x.ln() * (x * polevl(x, &t::ELLPE_Q))
}

/// The largest `x` for which `Gamma(x)` is finite, and `log(pi)` (`cephes/const.h`).
const MAXGAM: f64 = 171.624_376_956_302_725;
const LOGPI: f64 = 1.144729885849400174143427351353058711647;

/// `sin(pi x)` with the argument reduced first, as Cephes does.
fn sinpi(x: f64) -> f64 {
    let (x, s) = if x.is_sign_negative() {
        (-x, -1.0)
    } else {
        (x, 1.0)
    };
    let r = x % 2.0;
    if r < 0.5 {
        s * (PI * r).sin()
    } else if r > 1.5 {
        s * (PI * (r - 2.0)).sin()
    } else {
        -s * (PI * (r - 1.0)).sin()
    }
}

/// Stirling's formula for `Gamma(x)`, `x > 33`.
fn stirf(x: f64) -> f64 {
    if x >= MAXGAM {
        return f64::INFINITY;
    }
    let mut w = 1.0 / x;
    w = 1.0 + w * polevl(w, &t::GAMMA_STIR);
    let mut y = x.exp();
    if x > t::MAXSTIR {
        // avoids the overflow of pow()
        let v = x.powf(0.5 * x - 0.25);
        y = v * (v / y);
    } else {
        y = x.powf(x - 0.5) / y;
    }
    SQRT2PI * y * w
}

/// `Gamma(x)`: the gamma function.
pub(super) fn gamma(mut x: f64) -> f64 {
    if !x.is_finite() {
        return if x > 0.0 { x } else { f64::NAN };
    }
    if x == 0.0 {
        return f64::INFINITY.copysign(x);
    }
    let q = x.abs();
    if q > 33.0 {
        if x >= 0.0 {
            return stirf(x);
        }
        let mut p = q.floor();
        if p == q {
            return f64::NAN;
        }
        let sgngam = if (p as i64) & 1 == 0 { -1.0 } else { 1.0 };
        let mut zz = q - p;
        if zz > 0.5 {
            p += 1.0;
            zz = q - p;
        }
        zz = q * sinpi(zz);
        if zz == 0.0 {
            return sgngam * f64::INFINITY;
        }
        return sgngam * (PI / (zz.abs() * stirf(q)));
    }
    // near a pole the series Gamma(x) = 1 / ((1 + euler x) x)
    let small = |z: f64, x: f64| {
        if x == 0.0 {
            f64::NAN
        } else {
            z / ((1.0 + 0.577_215_664_901_532_9 * x) * x)
        }
    };
    let mut z = 1.0;
    while x >= 3.0 {
        x -= 1.0;
        z *= x;
    }
    while x < 0.0 {
        if x > -1.0e-9 {
            return small(z, x);
        }
        z /= x;
        x += 1.0;
    }
    while x < 2.0 {
        if x < 1.0e-9 {
            return small(z, x);
        }
        z /= x;
        x += 1.0;
    }
    if x == 2.0 {
        return z;
    }
    x -= 2.0;
    let p = polevl(x, &t::GAMMA_P);
    let q = polevl(x, &t::GAMMA_Q);
    z * p / q
}

/// `log|Gamma(x)|` for large `x`.
fn lgam_large_x(x: f64) -> f64 {
    let q = (x - 0.5) * x.ln() - x + t::LS2PI;
    if x > 1.0e8 {
        return q;
    }
    let mut p = 1.0 / (x * x);
    p = ((7.936_507_936_507_936_5e-4 * p - 2.777_777_777_777_777_8e-3) * p
        + 0.083_333_333_333_333_33)
        / x;
    q + p
}

/// `lgam(x) = log|Gamma(x)|`.
pub(super) fn lgam(mut x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    if x < -34.0 {
        let q = -x;
        let w = lgam(q);
        let mut p = q.floor();
        if p == q {
            return f64::INFINITY;
        }
        let mut z = q - p;
        if z > 0.5 {
            p += 1.0;
            z = p - q;
        }
        z = q * sinpi(z);
        if z == 0.0 {
            return f64::INFINITY;
        }
        return LOGPI - z.ln() - w;
    }
    if x < 13.0 {
        let mut z = 1.0;
        let mut p = 0.0;
        let mut u = x;
        while u >= 3.0 {
            p -= 1.0;
            u = x + p;
            z *= u;
        }
        while u < 2.0 {
            if u == 0.0 {
                return f64::INFINITY;
            }
            z /= u;
            p += 1.0;
            u = x + p;
        }
        if z < 0.0 {
            z = -z;
        }
        if u == 2.0 {
            return z.ln();
        }
        p -= 2.0;
        x += p;
        p = x * polevl(x, &t::GAMMA_B) / p1evl(x, &t::GAMMA_C);
        return z.ln() + p;
    }
    if x > t::MAXLGM {
        return f64::INFINITY;
    }
    if x >= 1000.0 {
        return lgam_large_x(x);
    }
    let q = (x - 0.5) * x.ln() - x + t::LS2PI;
    let p = 1.0 / (x * x);
    q + polevl(p, &t::GAMMA_A) / x
}

/// `sici(x)`: the sine and cosine integrals `(Si(x), Ci(x))`; for negative `x` the real part of `Ci`.
pub(super) fn sici(x: f64) -> (f64, f64) {
    let (negative, x) = if x < 0.0 { (true, -x) } else { (false, x) };
    if x == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }
    if x.is_infinite() {
        return if negative {
            (-FRAC_PI_2, f64::NAN)
        } else {
            (FRAC_PI_2, 0.0)
        };
    }
    // (for x > 1e9 the C code first computes values that the asymptotic branch below overwrites)
    if x <= 4.0 {
        let z = x * x;
        let s = x * polevl(z, &t::SICI_SN) / polevl(z, &t::SICI_SD);
        let c = z * polevl(z, &t::SICI_CN) / polevl(z, &t::SICI_CD);
        return (if negative { -s } else { s }, EULER + x.ln() + c);
    }
    let (s, c) = (x.sin(), x.cos());
    let z = 1.0 / (x * x);
    let (f, g) = if x < 8.0 {
        (
            polevl(z, &t::SICI_FN4) / (x * p1evl(z, &t::SICI_FD4)),
            z * polevl(z, &t::SICI_GN4) / p1evl(z, &t::SICI_GD4),
        )
    } else {
        (
            polevl(z, &t::SICI_FN8) / (x * p1evl(z, &t::SICI_FD8)),
            z * polevl(z, &t::SICI_GN8) / p1evl(z, &t::SICI_GD8),
        )
    };
    let si = FRAC_PI_2 - f * c - g * s;
    (if negative { -si } else { si }, f * s - g * c)
}
