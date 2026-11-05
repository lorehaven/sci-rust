//! The inverses of the distribution functions with respect to their other parameters (`bdtrik`, `bdtrin`, `pdtrik`, `gdtria`,
//! `gdtrib`, `gdtrix`, `chdtriv`, `stdtridf`, `fdtridfd`, `btdtria`, `btdtrib`, `nbdtrik`, `nbdtrin`) and the non-central
//! chi-squared distribution (`chndtr`, `chndtrix`, `chndtridf`, `chndtrinc`). Each parameter is found by bisection on the
//! (continuous) distribution function, to full precision; SciPy's CDFLIB stops at a relative 1e-8.

use super::{betainc, chdtr, gammainc, gammaincc, gammaincinv, gammaln, stdtr};

/// The solution `t` of `f(t) = target` for a monotone `f` on `(lo, inf)` (or `(lo, hi)`), by bracketing then bisection; NaN if no
/// sign change is found.
fn solve(f: impl Fn(f64) -> f64, target: f64, lo: f64, hi: Option<f64>) -> f64 {
    if target.is_nan() {
        return f64::NAN;
    }
    let g = |t: f64| f(t) - target;
    let (mut a, mut b) = (lo, hi.unwrap_or(lo + 1.0));
    if hi.is_none() {
        // grow the upper end until the sign changes
        let ga = g(a + (b - a) * 1e-12);
        let mut tries = 0;
        while g(b).signum() == ga.signum() && tries < 400 {
            b *= 2.0;
            tries += 1;
        }
    }
    // approach the lower end from above when it is a singular boundary
    a += (b - a) * 1e-14;
    let (mut ga, gb) = (g(a), g(b));
    if ga.is_nan() || gb.is_nan() || ga.signum() == gb.signum() {
        return f64::NAN;
    }
    for _ in 0..300 {
        let mid = 0.5 * (a + b);
        let gm = g(mid);
        if gm == 0.0 {
            return mid;
        }
        if gm.signum() == ga.signum() {
            a = mid;
            ga = gm;
        } else {
            b = mid;
        }
        if (b - a) <= 2.0 * f64::EPSILON * mid.abs() {
            break;
        }
    }
    0.5 * (a + b)
}

fn valid_prob(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

/// `bdtrik(y, n, p)`: the `k` with `bdtr(k, n, p) = y`.
#[must_use]
pub fn bdtrik(y: f64, n: f64, p: f64) -> f64 {
    if !valid_prob(y) || !valid_prob(p) || n <= 0.0 {
        return f64::NAN;
    }
    solve(|k| betainc(n - k, k + 1.0, 1.0 - p), y, 0.0, Some(n))
}

/// `bdtrin(k, y, p)`: the `n` with `bdtr(k, n, p) = y`.
#[must_use]
pub fn bdtrin(k: f64, y: f64, p: f64) -> f64 {
    if !valid_prob(y) || !valid_prob(p) || k < 0.0 {
        return f64::NAN;
    }
    solve(|n| betainc(n - k, k + 1.0, 1.0 - p), y, k, None)
}

/// `pdtrik(p, m)`: the `k` with `pdtr(k, m) = p`.
#[must_use]
pub fn pdtrik(p: f64, m: f64) -> f64 {
    if !valid_prob(p) || m < 0.0 {
        return f64::NAN;
    }
    solve(|k| gammaincc(k + 1.0, m), p, 0.0, None)
}

/// `gdtria(p, b, x)`: the `a` with `gdtr(a, b, x) = p`.
#[must_use]
pub fn gdtria(p: f64, b: f64, x: f64) -> f64 {
    if !valid_prob(p) || b <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    solve(|a| gammainc(b, a * x), p, 0.0, None)
}

/// `gdtrib(a, p, x)`: the `b` with `gdtr(a, b, x) = p`.
#[must_use]
pub fn gdtrib(a: f64, p: f64, x: f64) -> f64 {
    if !valid_prob(p) || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    solve(|b| gammainc(b, a * x), p, 0.0, None)
}

/// `gdtrix(a, b, p)`: the `x` with `gdtr(a, b, x) = p`.
#[must_use]
pub fn gdtrix(a: f64, b: f64, p: f64) -> f64 {
    if !valid_prob(p) || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    gammaincinv(b, p) / a
}

/// `chdtriv(p, x)`: the degrees of freedom `v` with `chdtr(v, x) = p`.
#[must_use]
pub fn chdtriv(p: f64, x: f64) -> f64 {
    if !valid_prob(p) || x < 0.0 {
        return f64::NAN;
    }
    solve(|v| chdtr(v, x), p, 0.0, None)
}

/// `stdtridf(p, t)`: the degrees of freedom with `stdtr(df, t) = p`.
#[must_use]
pub fn stdtridf(p: f64, t: f64) -> f64 {
    if !valid_prob(p) {
        return f64::NAN;
    }
    solve(|df| stdtr(df, t), p, 0.0, None)
}

/// `fdtridfd(dfn, p, f)`: the denominator degrees of freedom with `fdtr(dfn, dfd, f) = p`.
#[must_use]
pub fn fdtridfd(dfn: f64, p: f64, f: f64) -> f64 {
    if !valid_prob(p) || dfn <= 0.0 || f < 0.0 {
        return f64::NAN;
    }
    solve(|dfd| super::fdtr(dfn, dfd, f), p, 0.0, None)
}

/// `btdtria(p, b, x)`: the `a` with `betainc(a, b, x) = p`.
#[must_use]
pub fn btdtria(p: f64, b: f64, x: f64) -> f64 {
    if !valid_prob(p) || b <= 0.0 || !valid_prob(x) {
        return f64::NAN;
    }
    solve(|a| betainc(a, b, x), p, 0.0, None)
}

/// `btdtrib(a, p, x)`: the `b` with `betainc(a, b, x) = p`.
#[must_use]
pub fn btdtrib(a: f64, p: f64, x: f64) -> f64 {
    if !valid_prob(p) || a <= 0.0 || !valid_prob(x) {
        return f64::NAN;
    }
    solve(|b| betainc(a, b, x), p, 0.0, None)
}

/// `nbdtrik(y, n, p)`: the `k` with `nbdtr(k, n, p) = y`.
#[must_use]
pub fn nbdtrik(y: f64, n: f64, p: f64) -> f64 {
    if !valid_prob(y) || !valid_prob(p) || n <= 0.0 {
        return f64::NAN;
    }
    solve(|k| betainc(n, k + 1.0, p), y, 0.0, None)
}

/// `nbdtrin(k, y, p)`: the `n` with `nbdtr(k, n, p) = y`.
#[must_use]
pub fn nbdtrin(k: f64, y: f64, p: f64) -> f64 {
    if !valid_prob(y) || !valid_prob(p) || k < 0.0 {
        return f64::NAN;
    }
    solve(|n| betainc(n, k + 1.0, p), y, 0.0, None)
}

/// `chndtr(x, df, nc)`: the distribution function of the non-central chi-squared distribution.
#[must_use]
pub fn chndtr(x: f64, df: f64, nc: f64) -> f64 {
    if x.is_nan() || df <= 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if nc == 0.0 {
        return chdtr(df, x);
    }
    // a Poisson(nc / 2) mixture of central chi-squared distributions, summed outwards from the mode
    let lam = nc / 2.0;
    let mode = lam.floor();
    let weight = |j: f64| (j * lam.ln() - lam - gammaln(j + 1.0)).exp();
    let mut total = 0.0;
    let mut j = mode;
    loop {
        let t = weight(j) * chdtr(df + 2.0 * j, x);
        total += t;
        j += 1.0;
        if (t < 1e-18 * total && j > mode + 5.0) || j > mode + 5000.0 {
            break;
        }
    }
    let mut j = mode - 1.0;
    while j >= 0.0 {
        let t = weight(j) * chdtr(df + 2.0 * j, x);
        total += t;
        if t < 1e-18 * total {
            break;
        }
        j -= 1.0;
    }
    total.min(1.0)
}

/// `chndtrix(p, df, nc)`: the `x` with `chndtr(x, df, nc) = p`.
#[must_use]
pub fn chndtrix(p: f64, df: f64, nc: f64) -> f64 {
    if !valid_prob(p) || df <= 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    solve(|x| chndtr(x, df, nc), p, 0.0, None)
}

/// `chndtridf(x, p, nc)`: the `df` with `chndtr(x, df, nc) = p`.
#[must_use]
pub fn chndtridf(x: f64, p: f64, nc: f64) -> f64 {
    if !valid_prob(p) || x < 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    solve(|df| chndtr(x, df, nc), p, 0.0, None)
}

/// `chndtrinc(x, df, p)`: the `nc` with `chndtr(x, df, nc) = p`.
#[must_use]
pub fn chndtrinc(x: f64, df: f64, p: f64) -> f64 {
    if !valid_prob(p) || x < 0.0 || df <= 0.0 {
        return f64::NAN;
    }
    solve(|nc| chndtr(x, df, nc), p, 0.0, None)
}
