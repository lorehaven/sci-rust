//! The gamma function and its relatives: `gamma`, `gammaln`, `gammasgn`, `rgamma`, `psi` and `polygamma`, the Hurwitz `zeta`,
//! `beta`, `betaln`, `poch`.
//!
//! The algorithms use no tables of fitted coefficients: Stirling's series (with the Bernoulli numbers, exact rationals) after a
//! recurrence upward, Taylor series in the zeta values around 1 and 2 where `gammaln` has its zeros, and the Euler-Maclaurin
//! sum for the Hurwitz zeta. Each is accurate to a few units in the last place.

use std::f64::consts::PI;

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

/// `gammaln(x)`: `ln |Gamma(x)|`. Infinite at zero and the negative integers.
#[must_use]
pub fn gammaln(x: f64) -> f64 {
    super::cephes::lgam(x)
}

/// `gamma(x)`: the gamma function. `inf` at `+0`, `-inf` at `-0`, NaN at the negative integers.
#[must_use]
pub fn gamma(x: f64) -> f64 {
    super::cephes::gamma(x)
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
    if x < 0.0 {
        f64::NAN
    } else {
        super::cephes::lgam(x)
    }
}

/// `psi(x)` (`digamma`): the logarithmic derivative of the gamma function.
#[must_use]
pub fn psi(x: f64) -> f64 {
    super::cephes::psi(x)
}

/// `zeta(s, q)`: the Hurwitz zeta function `sum_{n>=0} (n + q)^-s` (Euler-Maclaurin), for `s > 1`; `inf` at `s = 1`.
#[must_use]
pub fn hurwitz_zeta(s: f64, q: f64) -> f64 {
    super::cephes::zeta_hurwitz(s, q)
}

/// `scipy.special.zeta(x, q)` for `q = 1`: the Riemann zeta function for real `x`.
#[must_use]
pub fn zeta(x: f64) -> f64 {
    super::cephes::riemann_zeta(x)
}

/// `zetac(x)`: `zeta(x) - 1` for real `x`, without the cancellation for large `x`.
#[must_use]
pub fn zetac(x: f64) -> f64 {
    super::cephes::zetac(x)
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
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if lo > 0.0 && hi >= 20.0 {
        // `gammaln(hi) - gammaln(lo + hi)` from Stirling's series, without the cancellation of two large numbers
        return gammaln(lo) + lgam_ratio(lo, hi);
    }
    gammaln(a) + gammaln(b) - gammaln(a + b)
}

/// The correction of Stirling's series: `ln Gamma(x) = (x - 1/2) ln x - x + ln sqrt(2 pi) + stirling(x)`, for `x >= 20`.
fn stirling(x: f64) -> f64 {
    let r = 1.0 / x;
    let r2 = r * r;
    r * (1.0 / 12.0 - r2 * (1.0 / 360.0 - r2 * (1.0 / 1260.0 - r2 * (1.0 / 1680.0 - r2 / 1188.0))))
}

/// `ln Gamma(b) - ln Gamma(a + b)` for `a > 0` and `b >= 20` (`b >= a`), the large terms of the two Stirling series combined by hand.
fn lgam_ratio(a: f64, b: f64) -> f64 {
    let s = a + b;
    -(b - 0.5) * (a / b).ln_1p() - a * s.ln() + a + stirling(b) - stirling(s)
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
    // SciPy's own formula for large arguments, the difference of three log-gammas (so its rounding, which for arguments like (1e-5, 1e5)
    // is about 1e-10, is the one SciPy's has); `betaln` takes the cancellation out
    let l = gammaln(a) + gammaln(b) - gammaln(a + b);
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
