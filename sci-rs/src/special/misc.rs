//! The convenience functions of `scipy.special`: sigmoids, entropy terms, loss functions, accurate elementary functions, the Box-Cox
//! transformations, the degree trigonometric functions, and the combinatorial functions.

use std::f64::consts::PI;

use super::gamma::{gamma, gammaln, gammasgn};

/// `expit(x) = 1 / (1 + e^-x)`: the logistic sigmoid.
#[must_use]
pub fn expit(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

/// `logit(p) = ln(p / (1 - p))`.
#[must_use]
pub fn logit(p: f64) -> f64 {
    if p.is_nan() {
        return p;
    }
    if p < 0.0 || p > 1.0 {
        return f64::NAN;
    }
    if (0.3..=0.7).contains(&p) {
        // ln(1 + (2p - 1) / (1 - p)), accurate near one half
        return ((2.0 * p - 1.0) / (1.0 - p)).ln_1p();
    }
    (p / (1.0 - p)).ln()
}

/// `log_expit(x) = ln(expit(x))`, without overflow.
#[must_use]
pub fn log_expit(x: f64) -> f64 {
    if x < 0.0 {
        x - x.exp().ln_1p()
    } else {
        -(-x).exp().ln_1p()
    }
}

/// `xlogy(x, y) = x ln y`, zero where `x` is zero (and `y` not NaN).
#[must_use]
pub fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 && !y.is_nan() {
        0.0
    } else {
        x * y.ln()
    }
}

/// `xlog1py(x, y) = x ln(1 + y)`, zero where `x` is zero (and `y` not NaN).
#[must_use]
pub fn xlog1py(x: f64, y: f64) -> f64 {
    if x == 0.0 && !y.is_nan() {
        0.0
    } else {
        x * y.ln_1p()
    }
}

/// `entr(x) = -x ln x` for `x > 0`, 0 at 0, `-inf` below.
#[must_use]
pub fn entr(x: f64) -> f64 {
    if x.is_nan() {
        x
    } else if x > 0.0 {
        -x * x.ln()
    } else if x == 0.0 {
        0.0
    } else {
        f64::NEG_INFINITY
    }
}

/// `rel_entr(x, y) = x ln(x / y)` for positive `x` and `y`; 0 for `x = 0, y >= 0`; `inf` otherwise.
#[must_use]
pub fn rel_entr(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 && y > 0.0 {
        x * (x / y).ln()
    } else if x == 0.0 && y >= 0.0 {
        0.0
    } else {
        f64::INFINITY
    }
}

/// `kl_div(x, y) = x ln(x / y) - x + y` for positive `x` and `y`; `y` for `x = 0, y >= 0`; `inf` otherwise.
#[must_use]
pub fn kl_div(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 && y > 0.0 {
        x * (x / y).ln() - x + y
    } else if x == 0.0 && y >= 0.0 {
        y
    } else {
        f64::INFINITY
    }
}

/// `huber(delta, r)`: the Huber loss.
#[must_use]
pub fn huber(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        return f64::INFINITY;
    }
    if delta.is_nan() || r.is_nan() {
        return f64::NAN;
    }
    let a = r.abs();
    if a <= delta {
        0.5 * r * r
    } else {
        delta * (a - 0.5 * delta)
    }
}

/// `pseudo_huber(delta, r)`: the smooth Huber loss `delta^2 (sqrt(1 + (r / delta)^2) - 1)`.
#[must_use]
pub fn pseudo_huber(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        return f64::INFINITY;
    }
    if delta == 0.0 || r.is_infinite() {
        return if delta == 0.0 { 0.0 } else { f64::INFINITY };
    }
    delta * delta * ((1.0 + (r / delta) * (r / delta)).sqrt() - 1.0)
}

/// `exp2(x) = 2^x`.
#[must_use]
pub fn exp2(x: f64) -> f64 {
    x.exp2()
}

/// `exp10(x) = 10^x`.
#[must_use]
pub fn exp10(x: f64) -> f64 {
    10.0_f64.powf(x)
}

/// `cosm1(x) = cos x - 1`, accurate for small `x`.
#[must_use]
pub fn cosm1(x: f64) -> f64 {
    if x.is_infinite() {
        return f64::NAN;
    }
    let s = (0.5 * x).sin();
    0.0 - 2.0 * s * s
}

/// `powm1(x, y) = x^y - 1`, accurate when it is small.
#[must_use]
pub fn powm1(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 0.0;
    }
    if x > 0.0 {
        return (y * x.ln()).exp_m1();
    }
    x.powf(y) - 1.0
}

/// Angles beyond this many degrees have lost their meaning (the cephes limit): the degree functions give zero.
const DEGREE_LIMIT: f64 = 1.0e14;

/// The sine of an angle in degrees, exact at multiples of 90 degrees.
#[must_use]
pub fn sindg(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    if a > DEGREE_LIMIT {
        return 0.0;
    }
    let mut sign = if x < 0.0 { -1.0 } else { 1.0 };
    let mut r = a % 360.0;
    if r >= 180.0 {
        sign = -sign;
        r -= 180.0;
    }
    if r > 90.0 {
        r = 180.0 - r;
    }
    sign * (r * (PI / 180.0)).sin()
}

/// The cosine of an angle in degrees, exact at multiples of 90 degrees.
#[must_use]
pub fn cosdg(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    if a > DEGREE_LIMIT {
        return 0.0;
    }
    sindg(a + 90.0)
}

/// `tan` or `cot` of an angle in degrees, as cephes' `tandg`: the argument reduced modulo 180 degrees and mapped into the first
/// quadrant (for the cotangent, to its complement).
fn tandg_(x: f64, cot: bool) -> f64 {
    const PI180: f64 = 1.745_329_251_994_329_6e-2;
    if x.is_nan() {
        return x;
    }
    let mut sign = 1.0;
    let mut a = x;
    if a < 0.0 {
        a = -a;
        sign = -1.0;
    }
    if a > DEGREE_LIMIT {
        return 0.0;
    }
    a -= 180.0 * (a / 180.0).floor();
    if cot {
        if a <= 90.0 {
            a = 90.0 - a;
        } else {
            a -= 90.0;
            sign = -sign;
        }
    } else if a > 90.0 {
        a = 180.0 - a;
        sign = -sign;
    }
    let z = a * PI180;
    if z == std::f64::consts::FRAC_PI_2 {
        f64::INFINITY
    } else if z == std::f64::consts::FRAC_PI_4 {
        sign
    } else {
        sign * z.tan()
    }
}

/// The tangent of an angle in degrees; infinite at the odd multiples of 90 degrees.
#[must_use]
pub fn tandg(x: f64) -> f64 {
    tandg_(x, false)
}

/// The cotangent of an angle in degrees.
#[must_use]
pub fn cotdg(x: f64) -> f64 {
    tandg_(x, true)
}

/// `radian(d, m, s)`: degrees, minutes and seconds in radians.
#[must_use]
pub fn radian(d: f64, m: f64, s: f64) -> f64 {
    (d + m / 60.0 + s / 3600.0) * (PI / 180.0)
}

/// `round(x)`: the nearest integer, halves to even.
#[must_use]
pub fn round(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// `boxcox(x, lmbda) = (x^lmbda - 1) / lmbda`, `ln x` at `lmbda = 0`.
#[must_use]
pub fn boxcox(x: f64, lmbda: f64) -> f64 {
    if x.is_nan() || lmbda.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return if lmbda > 0.0 {
            -1.0 / lmbda
        } else {
            f64::NEG_INFINITY
        };
    }
    if lmbda.abs() < 1e-19 {
        return x.ln();
    }
    (lmbda * x.ln()).exp_m1() / lmbda
}

/// `boxcox1p(x, lmbda) = ((1 + x)^lmbda - 1) / lmbda`, `ln(1 + x)` at `lmbda = 0`.
#[must_use]
pub fn boxcox1p(x: f64, lmbda: f64) -> f64 {
    if x.is_nan() || lmbda.is_nan() {
        return f64::NAN;
    }
    if x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return if lmbda > 0.0 {
            -1.0 / lmbda
        } else {
            f64::NEG_INFINITY
        };
    }
    let l = x.ln_1p();
    if lmbda.abs() < 1e-19 || l.abs() < 1e-289 {
        return l;
    }
    (lmbda * l).exp_m1() / lmbda
}

/// `inv_boxcox(y, lmbda)`: the inverse of `boxcox`.
#[must_use]
pub fn inv_boxcox(y: f64, lmbda: f64) -> f64 {
    if lmbda == 0.0 {
        y.exp()
    } else {
        ((lmbda * y).ln_1p() / lmbda).exp()
    }
}

/// `inv_boxcox1p(y, lmbda)`: the inverse of `boxcox1p`.
#[must_use]
pub fn inv_boxcox1p(y: f64, lmbda: f64) -> f64 {
    if lmbda == 0.0 {
        y.exp_m1()
    } else if (lmbda * y).abs() < 1e-154 {
        y
    } else {
        ((lmbda * y).ln_1p() / lmbda).exp_m1()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// combinatorics

/// `binom(n, k)`: the binomial coefficient for real arguments, `Gamma(n + 1) / (Gamma(k + 1) Gamma(n - k + 1))`.
#[must_use]
pub fn binom(n: f64, k: f64) -> f64 {
    if n.is_nan() || k.is_nan() {
        return f64::NAN;
    }
    if k == 0.0 {
        return 1.0;
    }
    if n == n.floor() && n < 0.0 {
        // SciPy gives NaN for a negative integer `n`
        return f64::NAN;
    }
    if k == k.floor() {
        // integer k: a short product, exact where the coefficient is
        if k < 0.0 {
            return 0.0;
        }
        if k == 0.0 {
            return 1.0;
        }
        if k == 1.0 {
            return n;
        }
        if k < 1e6 && n.abs() < 1e15 {
            if n == n.floor() && n >= 0.0 && k > n {
                return 0.0;
            }
            let kk = if n == n.floor() && n >= 0.0 && k > n / 2.0 {
                n - k
            } else {
                k
            };
            let mut num = 1.0;
            for i in 1..=(kk as i64) {
                num *= (n - kk + i as f64) / i as f64;
                if !num.is_finite() {
                    break;
                }
            }
            if num.is_finite() {
                return num;
            }
        }
    }
    let l = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0);
    let sign = gammasgn(n + 1.0) * gammasgn(k + 1.0) * gammasgn(n - k + 1.0);
    let g = gamma(n + 1.0) / (gamma(k + 1.0) * gamma(n - k + 1.0));
    if g.is_finite() && g != 0.0 {
        g
    } else {
        sign * l.exp()
    }
}

/// `comb(N, k, repetition)` with floating-point results: the number of combinations (zero where `N < 0`, `k < 0` or `k > N`).
#[must_use]
pub fn comb(n: f64, k: f64, repetition: bool) -> f64 {
    if repetition {
        return binom(n + k - 1.0, k);
    }
    if !(k <= n && n >= 0.0 && k >= 0.0) {
        return 0.0;
    }
    binom(n, k)
}

/// `comb(N, k, exact=True)`: the exact number of combinations, `None` if it does not fit 128 bits.
#[must_use]
pub fn comb_exact(n: u64, k: u64, repetition: bool) -> Option<u128> {
    let (n, k) = if repetition {
        if n == 0 && k == 0 {
            return Some(1);
        }
        if n == 0 {
            return Some(0);
        }
        (n + k - 1, k)
    } else {
        (n, k)
    };
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut r: u128 = 1;
    for i in 0..k {
        r = r.checked_mul(u128::from(n - i))? / u128::from(i + 1);
    }
    Some(r)
}

/// `perm(N, k)` with floating-point results: the number of permutations `N! / (N - k)!`.
#[must_use]
pub fn perm(n: f64, k: f64) -> f64 {
    if !(k <= n && n >= 0.0 && k >= 0.0) {
        return 0.0;
    }
    super::gamma::poch(n - k + 1.0, k)
}

/// `perm(N, k, exact=True)`: the exact number of permutations, `None` if it does not fit 128 bits.
#[must_use]
pub fn perm_exact(n: u64, k: u64) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let mut r: u128 = 1;
    for i in 0..k {
        r = r.checked_mul(u128::from(n - i))?;
    }
    Some(r)
}

/// `factorial(n)` with floating-point results: `Gamma(n + 1)`, zero for negative `n`.
#[must_use]
pub fn factorial(n: f64) -> f64 {
    if n.is_nan() {
        return n;
    }
    if n < 0.0 {
        return 0.0;
    }
    gamma(n + 1.0)
}

/// `factorial(n, exact=True)`: `n!`, `None` if it does not fit 128 bits (`n > 34`).
#[must_use]
pub fn factorial_exact(n: u64) -> Option<u128> {
    (2..=n).try_fold(1_u128, |acc, i| acc.checked_mul(u128::from(i)))
}

/// `factorial2(n)`: the double factorial `n!!` (floating point; zero for negative `n`).
#[must_use]
pub fn factorial2(n: f64) -> f64 {
    if n.is_nan() {
        return n;
    }
    if n < 0.0 {
        return 0.0;
    }
    if n == n.floor() {
        let mut r = 1.0;
        let mut i = n;
        while i > 1.0 {
            r *= i;
            i -= 2.0;
        }
        return r;
    }
    f64::NAN
}

/// `factorialk(n, k)`: the multifactorial `n(n - k)(n - 2k)...` (floating point; zero for negative `n`).
#[must_use]
pub fn factorialk(n: f64, k: u32) -> f64 {
    if n.is_nan() {
        return n;
    }
    if n < 0.0 {
        return 0.0;
    }
    let mut r = 1.0;
    let mut i = n;
    while i > 1.0 {
        r *= i;
        i -= f64::from(k);
    }
    r
}
