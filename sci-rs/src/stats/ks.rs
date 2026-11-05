//! The Kolmogorov-Smirnov tests: `ks_1samp`, `ks_2samp`, and the distribution of the statistic (`kstwo`).

use super::tests::TestResult;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn matmul(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * m];
    for i in 0..m {
        for k in 0..m {
            let aik = a[i * m + k];
            if aik != 0.0 {
                for j in 0..m {
                    c[i * m + j] += aik * b[k * m + j];
                }
            }
        }
    }
    c
}

/// `H^n` with a decimal exponent kept separately to avoid overflow.
fn m_power(a: &[f64], ea: i32, m: usize, n: usize) -> (Vec<f64>, i32) {
    if n == 1 {
        return (a.to_vec(), ea);
    }
    let (v, ev) = m_power(a, ea, m, n / 2);
    let b = matmul(&v, &v, m);
    let eb = 2 * ev;
    let (mut res, mut er) = if n.is_multiple_of(2) {
        (b, eb)
    } else {
        (matmul(a, &b, m), ea + eb)
    };
    if res[(m / 2) * m + m / 2] > 1e140 {
        res.iter_mut().for_each(|v| *v *= 1e-140);
        er += 140;
    }
    (res, er)
}

/// The distribution function `P(D_n < d)` of the two-sided Kolmogorov-Smirnov statistic for a sample of `n` (Marsaglia, Tsang and Wang).
fn kolmogn_cdf(n: usize, d: f64) -> f64 {
    let nf = n as f64;
    let k = (nf * d) as usize + 1;
    let m = 2 * k - 1;
    let h = k as f64 - nf * d;
    let mut hm = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            hm[i * m + j] = if i + 1 < j { 0.0 } else { 1.0 };
        }
    }
    for i in 0..m {
        hm[i * m] -= h.powi(i as i32 + 1);
        hm[(m - 1) * m + i] -= h.powi((m - i) as i32);
    }
    hm[(m - 1) * m] += if 2.0 * h - 1.0 > 0.0 {
        (2.0 * h - 1.0).powi(m as i32)
    } else {
        0.0
    };
    for i in 0..m {
        for j in 0..m {
            if i + 1 > j {
                for g in 1..=(i + 1 - j) {
                    hm[i * m + j] /= g as f64;
                }
            }
        }
    }
    let (q, mut eq) = m_power(&hm, 0, m, n);
    let mut s = q[(k - 1) * m + k - 1];
    for i in 1..=n {
        s = s * i as f64 / nf;
        if s < 1e-140 {
            s *= 1e140;
            eq -= 140;
        }
    }
    s * 10.0_f64.powi(eq)
}

/// `scipy.stats.kstwo.cdf(x, n)`: the distribution function of the two-sided Kolmogorov-Smirnov statistic for `n` observations.
#[must_use]
pub fn kstwo_cdf(x: f64, n: usize) -> f64 {
    if x.is_nan() || n == 0 {
        return f64::NAN;
    }
    let nf = n as f64;
    if x <= 1.0 / (2.0 * nf) {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x >= 0.5 && n <= 20_000 {
        // for x >= 1/2 the two tails cannot overlap: P(D >= x) = 2 P(D+ >= x)
        return 1.0 - (2.0 * sp::smirnov(u32::try_from(n).unwrap_or(u32::MAX), x)).min(1.0);
    }
    if nf * x > 100.0 || n > 20_000 {
        // far in the tail, or a very large sample: the limiting distribution with Stephens' correction
        let y = x * (nf.sqrt() + 0.12 + 0.11 / nf.sqrt());
        return 1.0 - sp::kolmogorov(y);
    }
    kolmogn_cdf(n, x).clamp(0.0, 1.0)
}

/// `scipy.stats.kstwo.sf(x, n)`.
#[must_use]
pub fn kstwo_sf(x: f64, n: usize) -> f64 {
    if x.is_nan() || n == 0 {
        return f64::NAN;
    }
    let nf = n as f64;
    if x <= 1.0 / (2.0 * nf) {
        return 1.0;
    }
    if x >= 1.0 {
        return 0.0;
    }
    if x >= 0.5 && n <= 20_000 {
        return (2.0 * sp::smirnov(u32::try_from(n).unwrap_or(u32::MAX), x)).min(1.0);
    }
    if nf * x > 100.0 || n > 20_000 {
        let y = x * (nf.sqrt() + 0.12 + 0.11 / nf.sqrt());
        return sp::kolmogorov(y);
    }
    1.0 - kolmogn_cdf(n, x)
}

/// How the p-value of a Kolmogorov-Smirnov test is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KsMethod {
    /// Exact for small samples, otherwise asymptotic.
    #[default]
    Auto,
    /// The exact distribution.
    Exact,
    /// The asymptotic distribution.
    Asymp,
}

/// `scipy.stats.ks_1samp(x, cdf, method)` for a continuous `cdf`, two-sided.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn ks_1samp(x: &[f64], cdf: impl Fn(f64) -> f64, method: KsMethod) -> Result<TestResult> {
    if x.is_empty() {
        return Err(value_error("Data passed to ks_1samp must not be empty"));
    }
    let n = x.len();
    let nf = n as f64;
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let cdfvals: Vec<f64> = s.iter().map(|&v| cdf(v)).collect();
    let dplus = cdfvals
        .iter()
        .enumerate()
        .map(|(i, c)| (i as f64 + 1.0) / nf - c)
        .fold(f64::NEG_INFINITY, f64::max);
    let dminus = cdfvals
        .iter()
        .enumerate()
        .map(|(i, c)| c - i as f64 / nf)
        .fold(f64::NEG_INFINITY, f64::max);
    let d = dplus.max(dminus);
    let exact = match method {
        KsMethod::Exact => true,
        KsMethod::Asymp => false,
        KsMethod::Auto => n <= 10_000,
    };
    let pvalue = if exact {
        kstwo_sf(d, n)
    } else {
        sp::kolmogorov(d * nf.sqrt())
    };
    Ok(TestResult {
        statistic: d,
        pvalue: pvalue.clamp(0.0, 1.0),
    })
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The probability that a random monotone lattice path from `(0, 0)` to `(m, n)` leaves the band `|x n - y m| < h g`.
fn outer_prob_inside(m: usize, n: usize, g: usize, h: usize) -> f64 {
    let (m, n) = if m < n { (n, m) } else { (m, n) };
    let bound = (h * g) as i128;
    let allowed =
        |i: usize, j: usize| -> bool { ((i * n) as i128 - (j * m) as i128).abs() < bound };
    // f[j] holds the fraction of paths to (i, j) that stay inside, for the current i
    let mut f = vec![0.0_f64; n + 1];
    f[0] = 1.0;
    for j in 1..=n {
        f[j] = if allowed(0, j) { f[j - 1] } else { 0.0 };
    }
    for i in 1..=m {
        let mut left = f.clone();
        for j in 0..=n {
            let up = f[j];
            let value = if !allowed(i, j) {
                0.0
            } else if j == 0 {
                up
            } else {
                (i as f64 * up + j as f64 * left[j - 1]) / (i + j) as f64
            };
            left[j] = value;
        }
        f = left;
    }
    (1.0 - f[n]).clamp(0.0, 1.0)
}

/// `scipy.stats.ks_2samp(data1, data2, method)`, two-sided.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn ks_2samp(data1: &[f64], data2: &[f64], method: KsMethod) -> Result<TestResult> {
    if data1.is_empty() || data2.is_empty() {
        return Err(value_error("Data passed to ks_2samp must not be empty"));
    }
    let (n1, n2) = (data1.len(), data2.len());
    let mut a = data1.to_vec();
    let mut b = data2.to_vec();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    b.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let mut all: Vec<f64> = a.iter().chain(&b).copied().collect();
    all.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let cdf = |s: &[f64], v: f64, n: usize| s.partition_point(|&q| q <= v) as f64 / n as f64;
    let mut d = all
        .iter()
        .map(|&v| (cdf(&a, v, n1) - cdf(&b, v, n2)).abs())
        .fold(0.0, f64::max);
    let g = gcd(n1, n2);
    let lcm = (n1 / g) * n2;
    let h = (d * lcm as f64).round() as usize;
    d = h as f64 / lcm as f64;
    if h == 0 {
        return Ok(TestResult {
            statistic: d,
            pvalue: 1.0,
        });
    }
    let exact = match method {
        KsMethod::Exact => true,
        KsMethod::Asymp => false,
        KsMethod::Auto => n1.max(n2) <= 10_000,
    };
    let pvalue = if exact {
        outer_prob_inside(n1, n2, g, h)
    } else {
        let (m, n) = (n1.max(n2) as f64, n1.min(n2) as f64);
        let en = m * n / (m + n);
        kstwo_sf(d, en.round() as usize)
    };
    Ok(TestResult {
        statistic: d,
        pvalue: pvalue.clamp(0.0, 1.0),
    })
}

/// `scipy.stats.kstest(rvs, cdf)` for a sample against a cumulative distribution function (the one-sample test of
/// [`ks_1samp`]); for two samples use [`ks_2samp`].
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn kstest(x: &[f64], cdf: impl Fn(f64) -> f64, method: KsMethod) -> Result<TestResult> {
    ks_1samp(x, cdf, method)
}
