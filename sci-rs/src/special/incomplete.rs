//! The regularised incomplete beta function `betainc`, `betaincc` and their inverses (by the continued fraction of Lentz); the
//! incomplete gamma functions delegate to [`super::igam`].

use super::erf::ndtri;
use super::gamma::betaln;

/// `gammainc(a, x)`: the regularised lower incomplete gamma function `P(a, x)`.
#[must_use]
pub fn gammainc(a: f64, x: f64) -> f64 {
    super::igam::igam(a, x)
}

/// `gammaincc(a, x)`: the regularised upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`.
#[must_use]
pub fn gammaincc(a: f64, x: f64) -> f64 {
    super::igam::igamc(a, x)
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

/// `gammaincinv(a, y)`: the `x` with `gammainc(a, x) = y`.
#[must_use]
pub fn gammaincinv(a: f64, y: f64) -> f64 {
    super::igam::igami(a, y)
}

/// `gammainccinv(a, y)`: the `x` with `gammaincc(a, x) = y`.
#[must_use]
pub fn gammainccinv(a: f64, y: f64) -> f64 {
    super::igam::igamci(a, y)
}

// ---------------------------------------------------------------------------------------------------------------------
// beta

/// `betaln(a, b)` for the parameters of the last call on this thread: a distribution evaluates the incomplete beta function many times
/// with the same parameters, and the three `lgam` calls cost more than the rest of an evaluation.
pub(crate) fn betaln_cached(a: f64, b: f64) -> f64 {
    // `betaln` is symmetric (its sums commute exactly), so key on the ordered pair: a quantile search alternates `(1/2, df/2)` and
    // `(df/2, 1/2)` and would otherwise evict the entry on every call
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    thread_local! {
        static LAST: std::cell::Cell<(f64, f64, f64)> = const { std::cell::Cell::new((f64::NAN, f64::NAN, 0.0)) };
    }
    LAST.with(|last| {
        let (ka, kb, v) = last.get();
        if ka == a && kb == b {
            return v;
        }
        let v = betaln(a, b);
        last.set((a, b, v));
        v
    })
}

/// The continued fraction of the incomplete beta function by the forward recurrence of its convergents, with the partial
/// numerators and denominators kept as fractions `N/D` so that the loop holds no division (the recurrence is scaled by the product
/// of the `D`, which leaves the ratio of the convergents unchanged). Falls back to Lentz's algorithm if the result is not finite
/// or the loop does not settle, and for parameters above 1e4.
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    // for very large parameters the convergents change too slowly for the test below (a Student `t` with 1e8 degrees of freedom
    // lands here): Lentz's algorithm keeps its accuracy there
    if a.max(b) > 1e4 {
        return beta_cf_lentz(a, b, x);
    }
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    // convergents A/B of 1/(1 + a1/(1 + a2/(1 + ...))): A0 = 0, B0 = 1; first term c1 = 1; second term c2 = a1
    let (mut a_prev, mut a_cur) = (0.0_f64, 1.0_f64);
    let (mut b_prev, mut b_cur) = (1.0_f64, 1.0_f64);
    let mut d_prev = 1.0_f64;
    {
        let (n, d) = (-qab * x, qap);
        let (an, bn) = (
            d * a_cur + n * d_prev * a_prev,
            d * b_cur + n * d_prev * b_prev,
        );
        a_prev = a_cur;
        b_prev = b_cur;
        a_cur = an;
        b_cur = bn;
        d_prev = d;
    }
    for m in 1..10_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let (a_old, b_old) = (a_cur, b_cur);
        let (n, d) = (m * (b - m) * x, (qam + m2) * (a + m2));
        let (an, bn) = (
            d * a_cur + n * d_prev * a_prev,
            d * b_cur + n * d_prev * b_prev,
        );
        a_prev = a_cur;
        b_prev = b_cur;
        a_cur = an;
        b_cur = bn;
        d_prev = d;
        let (n, d) = (-(a + m) * (qab + m) * x, (a + m2) * (qap + m2));
        let (an, bn) = (
            d * a_cur + n * d_prev * a_prev,
            d * b_cur + n * d_prev * b_prev,
        );
        a_prev = a_cur;
        b_prev = b_cur;
        a_cur = an;
        b_cur = bn;
        d_prev = d;
        // converged when the last two terms left the ratio unchanged: A B_old - A_old B within rounding of A B_old
        let (p, q) = (a_cur * b_old, a_old * b_cur);
        if (p - q).abs() <= 4e-16 * p.abs() {
            let h = a_cur / b_cur;
            return if h.is_finite() {
                h
            } else {
                beta_cf_lentz(a, b, x)
            };
        }
        if b_cur.abs() > 1e120 || a_cur.abs() > 1e120 {
            for v in [&mut a_cur, &mut a_prev, &mut b_cur, &mut b_prev] {
                *v *= 1e-120;
            }
        }
    }
    beta_cf_lentz(a, b, x)
}

/// Lentz's continued fraction for the incomplete beta function.
fn beta_cf_lentz(a: f64, b: f64, x: f64) -> f64 {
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
    let lnpre = a * x.ln() + b * (-x).ln_1p() - betaln_cached(a, b);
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

/// `betainc(a, b, x)` for `x` given together with its complement `y = 1 - x` worked out exactly by the caller: where `x` is close to
/// one, `1 - x` computed here would have lost most of its digits. For `0 < x < 1` and positive finite parameters; the other cases are
/// those of [`betainc`].
#[must_use]
pub(crate) fn betainc_xy(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 && x > 0.0 && x < 1.0 && y > 0.0 {
        return if x < (a + 1.0) / (a + b + 2.0) {
            beta_direct_xy(a, b, x, y)
        } else {
            1.0 - beta_direct_xy(b, a, y, x)
        };
    }
    betainc(a, b, x)
}

/// [`beta_direct`] with `y = 1 - x` supplied: the logarithms of `x` and of `y` are each taken from the argument that has the digits
/// (`ln x` as `ln_1p(-y)` when `x` is near one, `ln y` as `ln_1p(-x)` when `y` is near one).
fn beta_direct_xy(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let ln_x = if x > 0.5 { (-y).ln_1p() } else { x.ln() };
    let ln_y = if y > 0.5 { (-x).ln_1p() } else { y.ln() };
    let lnpre = a * ln_x + b * ln_y - betaln_cached(a, b);
    lnpre.exp() * beta_cf(a, b, x) / a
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
    ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - betaln_cached(a, b)).exp()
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

#[cfg(test)]
mod beta_cf_tests {
    use super::*;

    #[test]
    fn division_free_fraction_matches_lentz() {
        for &a in &[0.01, 0.5, 1.0, 2.0, 3.5, 10.0, 100.0, 1e3, 1e4, 5e7] {
            for &b in &[0.01, 0.5, 1.0, 3.0, 7.5, 50.0, 1e3, 1e4] {
                let turn = (a + 1.0) / (a + b + 2.0);
                for k in 1..=19 {
                    let x = turn * f64::from(k) / 20.0;
                    let (f, g) = (beta_cf(a, b, x), beta_cf_lentz(a, b, x));
                    assert!(
                        (f - g).abs() <= 1e-13 * g.abs(),
                        "a={a} b={b} x={x}: {f} vs {g}"
                    );
                }
            }
        }
    }

    #[test]
    fn betainc_special_values() {
        assert!(betainc(2.0, 3.0, f64::NAN).is_nan());
        assert_eq!(betainc(2.0, 3.0, 0.0), 0.0);
        assert_eq!(betainc(2.0, 3.0, 1.0), 1.0);
        assert!((betainc(2.0, 3.0, 0.5) - 0.6875).abs() < 1e-15);
        assert!((betainc(1.0, 1.0, 0.3) - 0.3).abs() < 1e-15);
        assert!(betainc(f64::INFINITY, 2.0, 0.5) == 0.0);
    }
}
