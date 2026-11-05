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
    let x = df / (df + t * t);
    let tail = 0.5 * betainc(0.5 * df, 0.5, x);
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
    // the smaller tail 2 min(p, 1 - p) = I_x(df/2, 1/2), x = df / (df + t^2)
    let tail = 2.0 * p.min(1.0 - p);
    let x = betaincinv(0.5 * df, 0.5, tail);
    let t = (df * (1.0 - x) / x).sqrt();
    if p > 0.5 { t } else { -t }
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
