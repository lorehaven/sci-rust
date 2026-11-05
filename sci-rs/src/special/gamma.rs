//! The gamma function and its relatives: `gamma`, `gammaln`, `gammasgn`, `rgamma`, `psi` and `polygamma`, the Hurwitz `zeta`,
//! `beta`, `betaln`, `poch`.
//!
//! The algorithms use no tables of fitted coefficients: Stirling's series (with the Bernoulli numbers, exact rationals) after a
//! recurrence upward, Taylor series in the zeta values around 1 and 2 where `gammaln` has its zeros, and the Euler-Maclaurin
//! sum for the Hurwitz zeta. Each is accurate to a few units in the last place.

use std::f64::consts::PI;
use std::sync::OnceLock;

/// `B_{2k}` for `k = 1..=15` as `(numerator, denominator)`.
const BERNOULLI: [(f64, f64); 15] = [
    (1.0, 6.0),
    (-1.0, 30.0),
    (1.0, 42.0),
    (-1.0, 30.0),
    (5.0, 66.0),
    (-691.0, 2730.0),
    (7.0, 6.0),
    (-3617.0, 510.0),
    (43867.0, 798.0),
    (-174_611.0, 330.0),
    (854_513.0, 138.0),
    (-236_364_091.0, 2730.0),
    (8_553_103.0, 6.0),
    (-23_749_461_029.0, 870.0),
    (8_615_841_276_005.0, 14322.0),
];

fn bernoulli(k: usize) -> f64 {
    let (n, d) = BERNOULLI[k - 1];
    n / d
}

const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;
const GAMMA_OVERFLOW: f64 = 171.624_376_956_302_7;

/// `sin(pi x)` with the argument reduced exactly first.
pub(crate) fn sinpi(x: f64) -> f64 {
    let r = x - 2.0 * (x / 2.0).round();
    // r in [-1, 1]
    let r = if r > 0.5 {
        1.0 - r
    } else if r < -0.5 {
        -1.0 - r
    } else {
        r
    };
    (PI * r).sin()
}

/// `cos(pi x)` with the argument reduced exactly first.
pub(crate) fn cospi(x: f64) -> f64 {
    let r = (x - 2.0 * (x / 2.0).round()).abs();
    if r == 0.5 {
        0.0
    } else if r > 0.5 {
        -(PI * (1.0 - r)).cos()
    } else {
        (PI * r).cos()
    }
}

/// Stirling's series correction `sum B_2k / (2k (2k-1) x^(2k-1))`, for `x >= 10`.
fn stirling_series(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let mut term = inv;
    let mut sum = 0.0;
    for k in 1..=15 {
        sum += bernoulli(k) / ((2 * k) as f64 * (2 * k - 1) as f64) * term;
        term *= inv2;
    }
    sum
}

/// `ln Gamma(x)` for `x >= 10`.
fn lgamma_stirling(x: f64) -> f64 {
    (x - 0.5) * x.ln() - x + LN_SQRT_2PI + stirling_series(x)
}

/// `zeta(2..=60)`, computed with the Euler-Maclaurin sum.
fn zeta_table() -> &'static [f64; 61] {
    static TABLE: OnceLock<[f64; 61]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0; 61];
        for (k, slot) in t.iter_mut().enumerate().skip(2) {
            *slot = hurwitz_zeta(k as f64, 1.0);
        }
        t
    })
}

/// `ln Gamma(1 + z)` for `|z| <= 0.5` by its Taylor series in the zeta values.
fn lgamma1p_taylor(z: f64) -> f64 {
    let zt = zeta_table();
    let mut sum = 0.0;
    let mut power = z * z;
    // -gamma z + sum_{k>=2} zeta(k) (-z)^k / k
    let mut sign = 1.0;
    for (k, zk) in zt.iter().enumerate().skip(2) {
        sum += sign * zk * power / k as f64;
        power *= z;
        sign = -sign;
        if k > 40 && power.abs() < 1e-18 {
            break;
        }
    }
    -EULER_GAMMA * z + sum
}

/// `gammaln(x)`: `ln |Gamma(x)|`. Infinite at zero and the negative integers.
#[must_use]
pub fn gammaln(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return x;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::INFINITY;
        }
        // reflection: ln|Gamma(x)| = ln(pi / |sin(pi x)|) - ln Gamma(1 - x)
        return (PI / sinpi(x).abs()).ln() - gammaln(1.0 - x);
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if (x - 1.0).abs() <= 0.5 {
        return lgamma1p_taylor(x - 1.0);
    }
    if (x - 2.0).abs() <= 0.5 {
        let z = x - 2.0;
        return lgamma1p_taylor(z) + z.ln_1p();
    }
    if x >= 10.0 {
        return lgamma_stirling(x);
    }
    // recurrence upward to 10 or more
    let mut y = x;
    let mut prod = 1.0;
    while y < 10.0 {
        prod *= y;
        y += 1.0;
    }
    lgamma_stirling(y) - prod.ln()
}

/// `gamma(x)`: the gamma function. `inf` at `+0`, `-inf` at `-0`, NaN at the negative integers.
#[must_use]
pub fn gamma(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if x.is_infinite() {
        return if x > 0.0 { f64::INFINITY } else { f64::NAN };
    }
    if x < 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        let s = sinpi(x);
        let g = gamma(1.0 - x);
        // for very negative x the result underflows to zero
        return PI / (s * g);
    }
    if x > GAMMA_OVERFLOW {
        return f64::INFINITY;
    }
    if x == x.floor() && x <= 171.0 {
        let mut p = 1.0;
        let mut k = 2.0;
        while k < x {
            p *= k;
            k += 1.0;
        }
        return p;
    }
    if x >= 15.0 {
        return gamma_stirling(x);
    }
    // recurrence upward to 15 or more
    let mut y = x;
    let mut prod = 1.0;
    while y < 15.0 {
        prod *= y;
        y += 1.0;
    }
    gamma_stirling(y) / prod
}

/// `Gamma(x)` for `x >= 15` by Stirling's series, with `x^x` split to postpone overflow.
fn gamma_stirling(x: f64) -> f64 {
    let w = stirling_series(x).exp();
    let y = (x / std::f64::consts::E).powf(x);
    let root = (2.0 * PI / x).sqrt();
    if x > 143.0 {
        // (x/e)^x alone would overflow with the rest still to multiply
        let half = (x / std::f64::consts::E).powf(0.5 * x);
        root * half * (w * half)
    } else {
        root * y * w
    }
}

/// `gammasgn(x)`: the sign of the gamma function (`1`, `-1`, and `0` at the poles).
#[must_use]
pub fn gammasgn(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return if x.is_sign_negative() { -1.0 } else { 1.0 };
    }
    if x > 0.0 {
        return 1.0;
    }
    if x == x.floor() || x.is_infinite() {
        return f64::NAN;
    }
    if (x.floor() as i64) % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// `rgamma(x)`: `1 / Gamma(x)`, zero at the poles.
#[must_use]
pub fn rgamma(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return x;
    }
    if x <= 0.0 && x == x.floor() {
        return 0.0;
    }
    if x > GAMMA_OVERFLOW {
        return 0.0;
    }
    if x < -170.0 {
        // 1 / Gamma(x) = Gamma(1 - x) sin(pi x) / pi would overflow in the first factor: use logs
        let l = gammaln(1.0 - x) + sinpi(x).abs().ln() - PI.ln();
        return sinpi(x).signum() * l.exp();
    }
    1.0 / gamma(x)
}

/// `loggamma(x)` for real `x`: `ln Gamma(x)`, NaN for negative `x` (as SciPy's real-valued ufunc), infinite at zero.
#[must_use]
pub fn loggamma(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    gammaln(x)
}

/// `psi(x)` (`digamma`): the logarithmic derivative of the gamma function.
#[must_use]
pub fn psi(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if x < 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        // psi(1 - x) - psi(x) = pi cot(pi x)
        return psi(1.0 - x) - PI * cospi(x) / sinpi(x);
    }
    // near the positive zero the sum below cancels: a Taylor series about it keeps the relative accuracy
    const ROOT: f64 = 1.461_632_144_968_362_3;
    const ROOT_HI: f64 = 1.461_632_144_968_362_3;
    const ROOT_LO: f64 = 0.0;
    if (x - ROOT).abs() < 0.2 {
        return psi_near_root(x - ROOT_HI - ROOT_LO);
    }
    let mut y = x;
    let mut acc = 0.0;
    while y < 10.0 {
        acc += 1.0 / y;
        y += 1.0;
    }
    let inv2 = 1.0 / (y * y);
    let mut term = inv2;
    let mut series = 0.0;
    for k in 1..=15 {
        series += bernoulli(k) / (2 * k) as f64 * term;
        term *= inv2;
    }
    y.ln() - 0.5 / y - series - acc
}

/// `psi(root + d)` by the Taylor series `sum psi^(n)(root) d^n / n!`, whose coefficients are `(-1)^(n+1) zeta(n+1, root)`.
fn psi_near_root(d: f64) -> f64 {
    const ROOT: f64 = 1.461_632_144_968_362_3;
    let mut sum = 0.0;
    let mut power = d;
    let mut sign = 1.0;
    for n in 1..60 {
        // psi^(n)(x) / n! = (-1)^(n+1) zeta(n + 1, x)
        sum += sign * hurwitz_zeta((n + 1) as f64, ROOT) * power;
        power *= d;
        sign = -sign;
        if power.abs() < 1e-20 {
            break;
        }
    }
    sum
}

/// `zeta(s, q)`: the Hurwitz zeta function `sum_{n>=0} (n + q)^-s` (Euler-Maclaurin), for `s > 1`; `inf` at `s = 1`.
#[must_use]
pub fn hurwitz_zeta(s: f64, q: f64) -> f64 {
    if s.is_nan() || q.is_nan() {
        return f64::NAN;
    }
    if s == 1.0 {
        return f64::INFINITY;
    }
    if s < 1.0 {
        return f64::NAN;
    }
    if q <= 0.0 {
        if q == q.floor() {
            return f64::INFINITY;
        }
        // negative q: the series is defined only for integer s
        if s != s.floor() {
            return f64::NAN;
        }
    }
    euler_maclaurin_zeta(s, q)
}

/// The Euler-Maclaurin sum for `zeta(s, q)`, valid for `q > 0` and any `s != 1`.
fn euler_maclaurin_zeta(s: f64, q: f64) -> f64 {
    const N: usize = 12;
    let mut sum = 0.0;
    for n in 0..N {
        sum += (q + n as f64).powf(-s);
    }
    let a = q + N as f64;
    sum += a.powf(1.0 - s) / (s - 1.0) + 0.5 * a.powf(-s);
    // sum_{k>=1} B_2k / (2k)! * s (s+1) ... (s+2k-2) a^(-s-2k+1)
    let mut fact = 1.0;
    let mut rising = s;
    let mut apow = a.powf(-s - 1.0);
    let inv2 = 1.0 / (a * a);
    for k in 1..=15_usize {
        fact *= ((2 * k - 1) * (2 * k)) as f64;
        let term = bernoulli(k) / fact * rising * apow;
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
            break;
        }
        rising *= (s + (2 * k - 1) as f64) * (s + (2 * k) as f64);
        apow *= inv2;
    }
    sum
}

/// `scipy.special.zeta(x, q)` for `q = 1`: the Riemann zeta function for real `x`.
#[must_use]
pub fn zeta(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x > 0.0 {
        return euler_maclaurin_zeta(x, 1.0);
    }
    if x == 0.0 {
        return -0.5;
    }
    if x < 0.0 && x == x.floor() && (x as i64) % 2 == 0 {
        return 0.0;
    }
    // the functional equation: zeta(s) = 2^s pi^(s-1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s)
    2.0_f64.powf(x) * PI.powf(x - 1.0) * sinpi(x / 2.0) * gamma(1.0 - x) * zeta(1.0 - x)
}

/// `zetac(x)`: `zeta(x) - 1` for real `x`, without the cancellation for large `x`.
#[must_use]
pub fn zetac(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x > 1.0 {
        if x >= 80.0 {
            return 2.0_f64.powf(-x);
        }
        // zeta(x) - 1 = zeta(x, 2)
        return hurwitz_zeta(x, 2.0);
    }
    zeta(x) - 1.0
}

/// `polygamma(n, x)`: the `n`-th derivative of `psi`.
#[must_use]
pub fn polygamma(n: u32, x: f64) -> f64 {
    if n == 0 {
        return psi(x);
    }
    let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
    sign * gamma(f64::from(n) + 1.0) * hurwitz_zeta(f64::from(n) + 1.0, x)
}

/// `betaln(a, b)`: `ln |Beta(a, b)|`.
#[must_use]
pub fn betaln(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let is_pole = |v: f64| v <= 0.0 && v == v.floor();
    if is_pole(a) || is_pole(b) {
        return f64::INFINITY;
    }
    if is_pole(a + b) {
        return f64::NEG_INFINITY;
    }
    gammaln(a) + gammaln(b) - gammaln(a + b)
}

/// `beta(a, b)`: the beta function `Gamma(a) Gamma(b) / Gamma(a + b)`.
#[must_use]
pub fn beta(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        return 0.0;
    }
    let is_pole = |v: f64| v <= 0.0 && v == v.floor();
    if is_pole(a) || is_pole(b) {
        return f64::INFINITY;
    }
    if is_pole(a + b) {
        return 0.0;
    }
    if a + b < GAMMA_OVERFLOW && a.abs() < 100.0 && b.abs() < 100.0 {
        let g = gamma(a + b);
        if g.is_finite() && g != 0.0 {
            return gamma(a) / g * gamma(b);
        }
    }
    let l = betaln(a, b);
    gammasgn(a) * gammasgn(b) * gammasgn(a + b) * l.exp()
}

/// `poch(z, m)`: the Pochhammer symbol `Gamma(z + m) / Gamma(z)`.
#[must_use]
pub fn poch(z: f64, m: f64) -> f64 {
    if z.is_nan() || m.is_nan() {
        return f64::NAN;
    }
    if m == 0.0 {
        return 1.0;
    }
    if z == 0.0 {
        return if m > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if m == m.floor() && m.abs() < 1e4 {
        // a short product is exact where the ratio of gammas is not
        let mut p = 1.0;
        if m > 0.0 {
            for k in 0..(m as i64) {
                p *= z + k as f64;
            }
            return p;
        }
        for k in 1..=(-m as i64) {
            p /= z - k as f64;
        }
        return p;
    }
    let l = gammaln(z + m) - gammaln(z);
    gammasgn(z + m) * gammasgn(z) * l.exp()
}

/// `multigammaln(a, d)`: the log of the multivariate gamma function of dimension `d`.
///
/// # Errors
/// `ValueError` if `d` is zero or `a <= (d - 1) / 2`.
pub fn multigammaln(a: f64, d: u32) -> crate::Result<f64> {
    if d < 1 {
        return Err(crate::NumError::new(
            crate::ErrorKind::Value,
            "d should be a positive integer (greater than 0)",
        ));
    }
    if a <= 0.5 * (f64::from(d) - 1.0) {
        return Err(crate::NumError::new(
            crate::ErrorKind::Value,
            format!(
                "condition a ({a}) > 0.5 * (d-1) ({}) not met",
                0.5 * (f64::from(d) - 1.0)
            ),
        ));
    }
    let dd = f64::from(d);
    let mut res = dd * (dd - 1.0) * 0.25 * PI.ln();
    for j in 1..=d {
        res += gammaln(a - f64::from(j - 1) * 0.5);
    }
    Ok(res)
}
