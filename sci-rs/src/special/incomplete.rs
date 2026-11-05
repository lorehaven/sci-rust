//! The regularised incomplete gamma and beta functions, `gammainc`, `gammaincc`, `betainc`, `betaincc` and their inverses.
//!
//! The prefactors are evaluated by Loader's saddle-point formula (`x^a e^-x / Gamma(a + 1)` without the cancellation of
//! logarithms), the sums by the power series and the continued fractions of Legendre and Lentz.

use std::f64::consts::PI;

use super::erf::ndtri;
use super::gamma::{betaln, gammaln};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

/// Stirling's error `ln Gamma(n + 1) - ((n + 1/2) ln n - n + ln sqrt(2 pi))`.
fn stirlerr(n: f64) -> f64 {
    if n >= 10.0 {
        let inv = 1.0 / n;
        let inv2 = inv * inv;
        // the first terms of the Stirling series
        const BERN: [f64; 8] = [
            1.0 / 12.0,
            -1.0 / 360.0,
            1.0 / 1260.0,
            -1.0 / 1680.0,
            1.0 / 1188.0,
            -691.0 / 360_360.0,
            1.0 / 156.0,
            -3617.0 / 122_400.0,
        ];
        let mut term = inv;
        let mut sum = 0.0;
        for c in BERN {
            sum += c * term;
            term *= inv2;
        }
        return sum;
    }
    if n == 0.0 {
        return f64::INFINITY;
    }
    gammaln(n + 1.0) - (n + 0.5) * n.ln() + n - LN_SQRT_2PI
}

/// Loader's `bd0(x, np) = x ln(x / np) + np - x`, without cancellation when `x` is near `np`.
fn bd0(x: f64, np: f64) -> f64 {
    if (x - np).abs() < 0.1 * (x + np) {
        let v = (x - np) / (x + np);
        let mut s = (x - np) * v;
        let mut ej = 2.0 * x * v;
        let v2 = v * v;
        for j in 1..1000 {
            ej *= v2;
            let s1 = s + ej / (2 * j + 1) as f64;
            if s1 == s {
                return s1;
            }
            s = s1;
        }
        return s;
    }
    x * (x / np).ln() + np - x
}

/// `x^a e^-x / Gamma(a + 1)` for `a > 0`, `x >= 0`.
fn dpois(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return if a == 0.0 { 1.0 } else { 0.0 };
    }
    (-stirlerr(a) - bd0(a, x)).exp() / (2.0 * PI * a).sqrt()
}

/// `P(a, x)` by its series, for `x < a + 1`.
fn p_series(a: f64, x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut n = a;
    for _ in 0..100_000 {
        n += 1.0;
        term *= x / n;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    dpois(a, x) * sum
}

/// `Q(a, x)` by Legendre's continued fraction, for `x >= a + 1`.
fn q_cf(a: f64, x: f64) -> f64 {
    let tiny = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..100_000 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-16 {
            break;
        }
    }
    // x^a e^-x / Gamma(a) = a dpois(a, x)
    a * dpois(a, x) * h
}

fn gamma_args_invalid(a: f64, x: f64) -> bool {
    a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0
}

/// `gammainc(a, x)`: the regularised lower incomplete gamma function `P(a, x)`.
#[must_use]
pub fn gammainc(a: f64, x: f64) -> f64 {
    if gamma_args_invalid(a, x) {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 1.0 } else { f64::NAN };
    }
    if x == 0.0 {
        return 0.0;
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 0.0 };
    }
    if x.is_infinite() {
        return 1.0;
    }
    if x < a + 1.0 || x < 1.0 {
        p_series(a, x)
    } else {
        1.0 - q_cf(a, x)
    }
}

/// `gammaincc(a, x)`: the regularised upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`.
#[must_use]
pub fn gammaincc(a: f64, x: f64) -> f64 {
    if gamma_args_invalid(a, x) {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    }
    if x == 0.0 {
        return 1.0;
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 1.0 };
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x < a + 1.0 || x < 1.0 {
        1.0 - p_series(a, x)
    } else {
        q_cf(a, x)
    }
}

/// `dP/dx = x^(a-1) e^-x / Gamma(a)`.
fn gamma_density(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return if a < 1.0 {
            f64::INFINITY
        } else if a == 1.0 {
            1.0
        } else {
            0.0
        };
    }
    a * dpois(a, x) / x
}

/// Solves `f(x) = target` for increasing (`sign = 1`) or decreasing (`sign = -1`) `f` by Newton's method kept inside a bracket.
fn solve_monotone(
    f: impl Fn(f64) -> f64,
    df: impl Fn(f64) -> f64,
    target: f64,
    increasing: bool,
    mut x: f64,
    mut lo: f64,
    mut hi: f64,
) -> f64 {
    for _ in 0..200 {
        let fx = f(x) - target;
        if fx == 0.0 {
            return x;
        }
        // the bracket narrows towards the root
        if (fx < 0.0) == increasing {
            lo = x;
        } else {
            hi = x;
        }
        let d = df(x);
        let mut next = x - fx / d;
        if !(next > lo && next < hi) || !next.is_finite() {
            next = if hi.is_infinite() {
                x * 2.0 + 1.0
            } else {
                0.5 * (lo + hi)
            };
        }
        if (next - x).abs() <= 1e-15 * next.abs() {
            return next;
        }
        x = next;
    }
    x
}

/// Wilson and Hilferty's starting value for the quantile of the gamma distribution with shape `a` at the normal score `z`.
fn wilson_hilferty(a: f64, z: f64) -> f64 {
    let c = 1.0 / (9.0 * a);
    let t = 1.0 - c + z * (c).sqrt();
    (a * t * t * t).max(1e-300)
}

/// `gammaincinv(a, y)`: the `x` with `gammainc(a, x) = y`.
#[must_use]
pub fn gammaincinv(a: f64, y: f64) -> f64 {
    if a.is_nan() || y.is_nan() || a <= 0.0 || !(0.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return 0.0;
    }
    if y == 1.0 {
        return f64::INFINITY;
    }
    if y > 0.9 {
        return gammainccinv(a, 1.0 - y);
    }
    let start = if a > 1.0 {
        wilson_hilferty(a, ndtri(y))
    } else {
        (y * super::gamma::gamma(a + 1.0)).powf(1.0 / a)
    };
    let start = if start.is_finite() && start > 0.0 {
        start
    } else {
        a
    };
    solve_monotone(
        |x| gammainc(a, x),
        |x| gamma_density(a, x),
        y,
        true,
        start,
        0.0,
        f64::INFINITY,
    )
}

/// `gammainccinv(a, y)`: the `x` with `gammaincc(a, x) = y`.
#[must_use]
pub fn gammainccinv(a: f64, y: f64) -> f64 {
    if a.is_nan() || y.is_nan() || a <= 0.0 || !(0.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    if y == 1.0 {
        return 0.0;
    }
    if y > 0.9 {
        return gammaincinv(a, 1.0 - y);
    }
    let start = if a > 1.0 {
        wilson_hilferty(a, -ndtri(y))
    } else {
        // Q(a, x) ~ x^(a-1) e^-x / Gamma(a) for large x
        (a.max(1.0) - ((y * super::gamma::gamma(a)).ln())).max(1.0)
    };
    solve_monotone(
        |x| gammaincc(a, x),
        |x| -gamma_density(a, x),
        y,
        false,
        start,
        0.0,
        f64::INFINITY,
    )
}

// ---------------------------------------------------------------------------------------------------------------------
// beta

/// Lentz's continued fraction for the incomplete beta function.
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    let tiny = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..100_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-16 {
            break;
        }
    }
    h
}

/// `x^a (1 - x)^b / (a B(a, b))` times the continued fraction: `I_x(a, b)` for `x` below the turning point.
fn beta_direct(a: f64, b: f64, x: f64) -> f64 {
    let lnpre = a * x.ln() + b * (-x).ln_1p() - betaln(a, b);
    lnpre.exp() * beta_cf(a, b, x) / a
}

/// `betainc(a, b, x)`: the regularised incomplete beta function `I_x(a, b)`.
#[must_use]
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a < 0.0 || b < 0.0 || !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return 0.5;
    }
    if a == 0.0 || a.is_infinite() && b.is_finite() && a > 0.0 && false {
        return 1.0;
    }
    if b == 0.0 {
        return 0.0;
    }
    if a.is_infinite() && b.is_infinite() {
        return if x < 0.5 {
            0.0
        } else if x == 0.5 {
            0.5
        } else {
            1.0
        };
    }
    if a.is_infinite() {
        return if x < 1.0 { 0.0 } else { 1.0 };
    }
    if b.is_infinite() {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x < (a + 1.0) / (a + b + 2.0) {
        beta_direct(a, b, x)
    } else {
        1.0 - beta_direct(b, a, 1.0 - x)
    }
}

/// `betaincc(a, b, x) = 1 - betainc(a, b, x)`.
#[must_use]
pub fn betaincc(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a < 0.0 || b < 0.0 || !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 && x > 0.0 && x < 1.0 {
        return if x < (a + 1.0) / (a + b + 2.0) {
            1.0 - beta_direct(a, b, x)
        } else {
            beta_direct(b, a, 1.0 - x)
        };
    }
    1.0 - betainc(a, b, x)
}

fn beta_density(a: f64, b: f64, x: f64) -> f64 {
    ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - betaln(a, b)).exp()
}

/// `betaincinv(a, b, y)`: the `x` with `betainc(a, b, x) = y`.
#[must_use]
pub fn betaincinv(a: f64, b: f64, y: f64) -> f64 {
    if a.is_nan() || b.is_nan() || y.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return 0.0;
    }
    if y == 1.0 {
        return 1.0;
    }
    if y > 0.9 {
        return betainccinv(a, b, 1.0 - y);
    }
    // a starting value from the normal approximation of the quantile (Abramowitz and Stegun 26.5.22)
    let start = if a > 1.0 && b > 1.0 {
        let r = ndtri(y);
        let lam = (r * r - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = r * (h + lam).sqrt() / h
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (lam + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let (lna, lnb) = ((a / (a + b)).ln(), (b / (a + b)).ln());
        let (t, u) = ((lna * a).exp() / a, (lnb * b).exp() / b);
        let w = t + u;
        if y < t / w {
            (a * w * y).powf(1.0 / a)
        } else {
            1.0 - (b * w * (1.0 - y)).powf(1.0 / b)
        }
    };
    let start = if start.is_finite() && start > 0.0 && start < 1.0 {
        start
    } else {
        0.5
    };
    solve_monotone(
        |x| betainc(a, b, x),
        |x| beta_density(a, b, x),
        y,
        true,
        start,
        0.0,
        1.0,
    )
}

/// `betainccinv(a, b, y)`: the `x` with `betaincc(a, b, x) = y`.
#[must_use]
pub fn betainccinv(a: f64, b: f64, y: f64) -> f64 {
    if a.is_nan() || b.is_nan() || y.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return 1.0;
    }
    if y == 1.0 {
        return 0.0;
    }
    if y > 0.5 {
        // betainc(x) = 1 - y is small: the subtraction is exact, and the equation well conditioned
        return betaincinv(a, b, 1.0 - y);
    }
    let guess = 1.0 - betaincinv(b, a, y);
    let start = if guess > 0.0 && guess < 1.0 {
        guess
    } else {
        0.5
    };
    solve_monotone(
        |x| betaincc(a, b, x),
        |x| -beta_density(a, b, x),
        y,
        false,
        start,
        0.0,
        1.0,
    )
}
