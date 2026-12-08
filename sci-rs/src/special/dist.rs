//! Distribution functions: the binomial `bdtr`, Poisson `pdtr`, chi-square `chdtr`, F `fdtr`, gamma `gdtr`, Student's t `stdtr`
//! and negative binomial `nbdtr`, and their complements and inverses, all through the incomplete gamma and beta functions.

use super::incomplete::{
    betainc, betaincc, betainccinv, betaincinv, gammainc, gammaincc, gammainccinv,
};

/// `bdtr(k, n, p)`: the binomial distribution function, the probability of at most `k` successes in `n` trials of probability `p`.
#[must_use]
pub fn bdtr(k: f64, n_real: f64, p: f64) -> f64 {
    let n = n_real.trunc();
    if k.is_nan() || n.is_nan() || p.is_nan() || !(0.0..=1.0).contains(&p) || n < 0.0 || k < 0.0 {
        return f64::NAN;
    }
    let k = k.floor();
    if k >= n {
        return 1.0;
    }
    betaincc(k + 1.0, n - k, p)
}

/// `bdtrc(k, n, p)`: the probability of more than `k` successes.
#[must_use]
pub fn bdtrc(k: f64, n_real: f64, p: f64) -> f64 {
    let n = n_real.trunc();
    if k.is_nan() || n.is_nan() || p.is_nan() || !(0.0..=1.0).contains(&p) || n < 0.0 {
        return f64::NAN;
    }
    let k = k.floor();
    if k < 0.0 {
        return 1.0;
    }
    if k >= n {
        return 0.0;
    }
    betainc(k + 1.0, n - k, p)
}

/// `bdtri(k, n, y)`: the `p` with `bdtr(k, n, p) = y`.
#[must_use]
pub fn bdtri(k: f64, n_real: f64, y: f64) -> f64 {
    let n = n_real.trunc();
    if k.is_nan()
        || n.is_nan()
        || y.is_nan()
        || !(0.0..=1.0).contains(&y)
        || n < 0.0
        || k < 0.0
        || k >= n
    {
        return f64::NAN;
    }
    let k = k.floor();
    betainccinv(k + 1.0, n - k, y)
}

/// `pdtr(k, m)`: the Poisson distribution function, the probability of at most `k` events with mean `m`.
#[must_use]
pub fn pdtr(k: f64, m: f64) -> f64 {
    if k.is_nan() || m.is_nan() || m < 0.0 || k < 0.0 {
        return f64::NAN;
    }
    gammaincc(k.floor() + 1.0, m)
}

/// `pdtrc(k, m)`: the probability of more than `k` events.
#[must_use]
pub fn pdtrc(k: f64, m: f64) -> f64 {
    if k.is_nan() || m.is_nan() || m < 0.0 || k < 0.0 {
        return f64::NAN;
    }
    gammainc(k.floor() + 1.0, m)
}

/// `pdtri(k, y)`: the mean `m` with `pdtr(k, m) = y`.
#[must_use]
pub fn pdtri(k: f64, y: f64) -> f64 {
    if k.is_nan() || y.is_nan() || !(0.0..1.0).contains(&y) || k < 0.0 {
        return f64::NAN;
    }
    gammainccinv(k.floor() + 1.0, y)
}

/// `chdtr(v, x)`: the chi-square distribution function with `v` degrees of freedom.
#[must_use]
pub fn chdtr(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() || v <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    gammainc(v / 2.0, x / 2.0)
}

/// `chdtrc(v, x)`: the chi-square survival function.
#[must_use]
pub fn chdtrc(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() || v <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    gammaincc(v / 2.0, x / 2.0)
}

/// `chdtri(v, y)`: the `x` with `chdtrc(v, x) = y`.
#[must_use]
pub fn chdtri(v: f64, y: f64) -> f64 {
    if v.is_nan() || y.is_nan() || v <= 0.0 || !(0.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    2.0 * gammainccinv(v / 2.0, y)
}

/// `fdtr(dfn, dfd, x)`: the F distribution function.
#[must_use]
pub fn fdtr(dfn: f64, dfd: f64, x: f64) -> f64 {
    if dfn.is_nan() || dfd.is_nan() || x.is_nan() || dfn <= 0.0 || dfd <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    betainc(dfn / 2.0, dfd / 2.0, dfn * x / (dfd + dfn * x))
}

/// `fdtrc(dfn, dfd, x)`: the F survival function.
#[must_use]
pub fn fdtrc(dfn: f64, dfd: f64, x: f64) -> f64 {
    if dfn.is_nan() || dfd.is_nan() || x.is_nan() || dfn <= 0.0 || dfd <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    betainc(dfd / 2.0, dfn / 2.0, dfd / (dfd + dfn * x))
}

/// `fdtri(dfn, dfd, p)`: the `x` with `fdtr(dfn, dfd, x) = p`.
#[must_use]
pub fn fdtri(dfn: f64, dfd: f64, p: f64) -> f64 {
    if dfn.is_nan()
        || dfd.is_nan()
        || p.is_nan()
        || dfn <= 0.0
        || dfd <= 0.0
        || !(0.0..=1.0).contains(&p)
    {
        return f64::NAN;
    }
    // betainc(dfn/2, dfd/2, w) = p with w = dfn x / (dfd + dfn x)
    let w = betaincinv(dfn / 2.0, dfd / 2.0, p);
    dfd * w / (dfn * (1.0 - w))
}

/// `gdtr(a, b, x)`: the gamma distribution function with rate `a` and shape `b`.
#[must_use]
pub fn gdtr(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || b <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    gammainc(b, a * x)
}

/// `gdtrc(a, b, x)`: the gamma survival function.
#[must_use]
pub fn gdtrc(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || b <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    gammaincc(b, a * x)
}

/// `stdtr(df, t)`: Student's t distribution function with `df` degrees of freedom.
#[must_use]
pub fn stdtr(df: f64, t: f64) -> f64 {
    if df.is_nan() || t.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if t == 0.0 {
        return 0.5;
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    if t * t < df {
        // the centre: the mass between 0 and t from the incomplete beta function at the small argument t^2 / (df + t^2), which keeps its
        // digits where df / (df + t^2) is close to one
        let w = df + t * t;
        let mass = 0.5 * super::incomplete::betainc_xy(0.5, 0.5 * df, t * t / w, df / w);
        return if t > 0.0 { 0.5 + mass } else { 0.5 - mass };
    }
    let tail = t_tail(df, t.abs());
    if t > 0.0 { 1.0 - tail } else { tail }
}

/// `stdtrit(df, p)`: the `t` with `stdtr(df, t) = p`.
#[must_use]
pub fn stdtrit(df: f64, p: f64) -> f64 {
    if df.is_nan() || p.is_nan() || df <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.5 {
        return 0.0;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let q = p.min(1.0 - p);
    if df >= 3.0
        && let Some(t) = stdtrit_newton(df, q)
    {
        return if p > 0.5 { t } else { -t };
    }
    // the smaller tail 2 min(p, 1 - p) = I_x(df/2, 1/2), x = df / (df + t^2)
    let tail = 2.0 * q;
    let x = betaincinv(0.5 * df, 0.5, tail);
    let t = (df * (1.0 - x) / x).sqrt();
    if p > 0.5 { t } else { -t }
}

/// The upper tail `P(T > t)` of Student's t distribution (`t > 0`).
fn t_tail(df: f64, t: f64) -> f64 {
    let s = df + t * t;
    0.5 * super::incomplete::betainc_xy(0.5 * df, 0.5, df / s, t * t / s)
}

/// Halley's correction of the Newton step `s` for the t density (whose log-derivative is `-(nu + 1) t / (nu + t^2)`): cubic instead of
/// quadratic convergence for one more multiplication. Falls back to `s` when the correction is not a small one.
fn halley(t: f64, nu: f64, s: f64) -> f64 {
    let k = (nu + 1.0) * t / (nu + t * t);
    let den = 1.0 - 0.5 * s * k;
    if den > 0.5 { s / den } else { s }
}

/// The positive `t` with `P(T > t) = q` (`0 < q < 0.5`, `df >= 3`): the Cornish-Fisher expansion about the normal quantile for a start,
/// then Newton's method on the tail itself (central quantiles) or on its logarithm against `ln t` (tails, where it is nearly linear).
/// `None` if it does not settle.
fn stdtrit_newton(df: f64, q: f64) -> Option<f64> {
    let z = -super::erf::ndtri(q);
    let nu = df;
    let z2 = z * z;
    let g1 = z * (z2 + 1.0) / 4.0;
    let g2 = z * (5.0 * z2 * z2 + 16.0 * z2 + 3.0) / 96.0;
    let g3 = z * (3.0 * z2 * z2 * z2 + 19.0 * z2 * z2 + 17.0 * z2 - 15.0) / 384.0;
    let mut t = z + g1 / nu + g2 / (nu * nu) + g3 / (nu * nu * nu);
    if !(t.is_finite() && t > 0.0) {
        t = z.max(1e-3);
    }
    // ln of the density's constant: -ln(sqrt(df)) - ln B(df/2, 1/2)
    let ln_c = -0.5 * nu.ln() - super::incomplete::betaln_cached(0.5 * nu, 0.5);
    let pdf = |t: f64| (ln_c - 0.5 * (nu + 1.0) * (t * t / nu).ln_1p()).exp();
    let ln_q = q.ln();
    // the mass between 0 and t, 0.5 - tail, from the incomplete beta function at the small argument t^2 / (df + t^2), where it is accurate
    let centre = |t: f64| {
        let w = nu + t * t;
        0.5 * super::incomplete::betainc_xy(0.5, 0.5 * nu, t * t / w, nu / w)
    };
    let target = 0.5 - q;
    for _ in 0..60 {
        let (step, converged) = if q > 0.25 {
            // t moves by (target - centre) / density
            let c = centre(t);
            (
                halley(t, nu, (target - c) / pdf(t)),
                (c - target).abs() <= 4.0 * f64::EPSILON * target,
            )
        } else if q > 0.1 {
            let tail = t_tail(nu, t);
            (
                halley(t, nu, (tail - q) / pdf(t)),
                (tail - q).abs() <= 4.0 * f64::EPSILON * q,
            )
        } else {
            // u = ln t moves by (ln tail - ln q) * tail / (density * t); as a step in t:
            let tail = t_tail(nu, t);
            let du = (tail.ln() - ln_q) * tail / (pdf(t) * t);
            (
                t * (du.exp() - 1.0),
                (tail - q).abs() <= 4.0 * f64::EPSILON * q,
            )
        };
        if !step.is_finite() {
            return None;
        }
        if converged {
            return Some(t);
        }
        let next = t + step;
        let next = if next > 0.0 { next } else { 0.5 * t };
        let done = (next - t).abs() <= 8.0 * f64::EPSILON * next;
        t = next;
        if done {
            return Some(t);
        }
    }
    None
}

/// `nbdtr(k, n, p)`: the negative binomial distribution function, at most `k` failures before the `n`-th success.
#[must_use]
pub fn nbdtr(k: f64, n: f64, p: f64) -> f64 {
    if k.is_nan() || n.is_nan() || p.is_nan() || !(0.0..=1.0).contains(&p) || n < 1.0 || k < 0.0 {
        return f64::NAN;
    }
    betainc(n, k.floor() + 1.0, p)
}

/// `nbdtrc(k, n, p)`: the negative binomial survival function.
#[must_use]
pub fn nbdtrc(k: f64, n: f64, p: f64) -> f64 {
    if k.is_nan() || n.is_nan() || p.is_nan() || !(0.0..=1.0).contains(&p) || n < 1.0 || k < 0.0 {
        return f64::NAN;
    }
    betaincc(n, k.floor() + 1.0, p)
}

/// `scipy.special.kolmogorov(y)`: the survival function of the Kolmogorov distribution (the limiting distribution of the
/// Kolmogorov-Smirnov statistic scaled by `sqrt(n)`).
#[must_use]
pub fn kolmogorov(y: f64) -> f64 {
    if y.is_nan() {
        return f64::NAN;
    }
    if y <= 0.0 {
        return 1.0;
    }
    if y < 1.0 {
        // the transformed series for the distribution function
        let mut cdf = 0.0;
        let c = -std::f64::consts::PI * std::f64::consts::PI / (8.0 * y * y);
        for k in 1..=50 {
            let odd = f64::from(2 * k - 1);
            let term = (c * odd * odd).exp();
            cdf += term;
            if term < 1e-300 || term < cdf * 1e-18 {
                break;
            }
        }
        let cdf = cdf * (2.0 * std::f64::consts::PI).sqrt() / y;
        return (1.0 - cdf).clamp(0.0, 1.0);
    }
    let mut sum = 0.0;
    for k in 1..=100 {
        let kf = f64::from(k);
        let term = (-2.0 * kf * kf * y * y).exp();
        sum += if k % 2 == 1 { term } else { -term };
        if term < 1e-18 * sum.abs().max(1e-300) {
            break;
        }
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

/// `scipy.special.kolmogi(p)`: the inverse of [`kolmogorov`].
#[must_use]
pub fn kolmogi(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, 10.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if kolmogorov(mid) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod t_quantile_tests {
    use super::*;

    /// The quantile through the inverse incomplete beta function, the path used for few degrees of freedom.
    fn through_betaincinv(df: f64, p: f64) -> f64 {
        let tail = 2.0 * p.min(1.0 - p);
        let x = betaincinv(0.5 * df, 0.5, tail);
        let t = (df * (1.0 - x) / x).sqrt();
        if p > 0.5 { t } else { -t }
    }

    #[test]
    fn newton_quantile_agrees_with_the_beta_inverse_and_round_trips() {
        let ps = [
            1e-300, 1e-100, 1e-30, 1e-12, 1e-8, 1e-5, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.45, 0.499,
            0.5001, 0.7, 0.9, 0.99, 0.999999,
        ];
        for df in [3.0, 3.5, 4.0, 5.0, 7.0, 10.0, 30.0, 100.0, 1e4, 1e8] {
            for &p in &ps {
                let t = stdtrit(df, p);
                let r = through_betaincinv(df, p);
                assert!(t.is_finite(), "df={df} p={p}");
                // the inverse beta path is the less accurate of the two near the median (about 1e-8 relative at p = 0.5001) and for huge df
                if p.min(1.0 - p) < 0.45 && df < 1e6 {
                    assert!(((t - r) / r).abs() < 5e-9, "df={df} p={p}: {t} vs {r}");
                }
                // the distribution function at the result is p, to a few units in the last place of the smaller tail
                let back = stdtr(df, t);
                let tol = 1e-12 * p.min(1.0 - p) + 1e-16;
                assert!(
                    (back - p).abs() < tol.max(4e-16),
                    "df={df} p={p}: stdtr = {back}"
                );
            }
        }
        // values of scipy.stats.t.ppf
        for (df, p, want) in [
            (3.0, 0.5001, 0.000_272_069_909_110_518_64),
            (5.0, 0.5001, 0.000_263_430_556_070_123_6),
            (3.0, 0.499, -0.002_720_703_521_734_108),
            (10.0, 0.3, -0.541_528_038_755_015_4),
            (5.0, 1e-5, -15.546_854_534_954_758),
            (1e8, 1e-8, -5.612_001_700_073_57),
            (1e8, 1e-5, -4.264_890_998_523_436),
            (1e4, 1e-12, -7.043_371_602_055_775_5),
            (100.0, 1e-30, -16.564_489_177_605_758),
            (1e4, 0.9, 1.281_636_229_730_477_4),
            (30.0, 1e-300, -50_178_575_360.505_08),
            (5.0, 1e-100, -1.568_392_559_099_337_8e20),
        ] {
            let got = stdtrit(df, p);
            assert!(
                ((got - want) / want).abs() < 1e-10,
                "df={df} p={p}: {got} vs {want}"
            );
        }
    }
}
