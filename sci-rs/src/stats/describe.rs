//! Descriptive statistics of a sample: `describe`, `skew`, `kurtosis`, `moment`, `mode`, `zscore`, means, trimmed statistics,
//! percentiles, ranks, entropy, circular statistics.

use std::f64::consts::PI;

use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn sum(a: &[f64]) -> f64 {
    // numpy's pairwise summation
    fn pairwise(a: &[f64]) -> f64 {
        let n = a.len();
        if n < 8 {
            let mut res = 0.0;
            for v in a {
                res += v;
            }
            res
        } else if n <= 128 {
            let mut r = [0.0; 8];
            r.copy_from_slice(&a[..8]);
            let mut i = 8;
            while i < n - (n % 8) {
                for j in 0..8 {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            let mut res = (r[0] + r[1]) + (r[2] + r[3]) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                res += a[i];
                i += 1;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            pairwise(&a[..n2]) + pairwise(&a[n2..])
        }
    }
    pairwise(a)
}

/// The arithmetic mean.
#[must_use]
pub fn mean(a: &[f64]) -> f64 {
    sum(a) / a.len() as f64
}

/// The variance with `ddof` degrees of freedom removed (`numpy.var`).
#[must_use]
pub fn var(a: &[f64], ddof: usize) -> f64 {
    let m = mean(a);
    let d: Vec<f64> = a.iter().map(|v| (v - m) * (v - m)).collect();
    sum(&d) / (a.len() as f64 - ddof as f64).max(0.0)
}

/// The standard deviation (`numpy.std`).
#[must_use]
pub fn std(a: &[f64], ddof: usize) -> f64 {
    var(a, ddof).sqrt()
}

/// From this length on, [`sorted`] tries a radix sort.
const RADIX_MIN: usize = 1024;

/// The sorted copy by an LSD radix sort on the order-preserving integer image of the values (six passes of eleven bits), the order
/// of [`sorted`] for a sample without NaN and without negative zero (the two zeros are equal there and keep their input order, which
/// the integer image cannot express); `None` for a sample with either.
fn radix_sorted(a: &[f64]) -> Option<Vec<f64>> {
    const BITS: usize = 11;
    const PASSES: usize = 6;
    const BUCKETS: usize = 1 << BITS;
    let mut keys: Vec<u64> = Vec::with_capacity(a.len());
    let mut bad = false;
    for &v in a {
        let b = v.to_bits();
        bad |= v.is_nan() | (b == 1 << 63);
        keys.push(if b >> 63 == 1 { !b } else { b | 1 << 63 });
    }
    if bad {
        return None;
    }
    let mut counts = vec![[0_usize; BUCKETS]; PASSES];
    for &k in &keys {
        for (p, c) in counts.iter_mut().enumerate() {
            c[(k >> (p * BITS)) as usize & (BUCKETS - 1)] += 1;
        }
    }
    let mut other = vec![0_u64; keys.len()];
    for (p, c) in counts.iter_mut().enumerate() {
        // a digit that is the same for every value leaves the order as it is
        if c.contains(&keys.len()) {
            continue;
        }
        let mut sum = 0;
        for n in c.iter_mut() {
            let here = *n;
            *n = sum;
            sum += here;
        }
        for &k in &keys {
            let slot = &mut c[(k >> (p * BITS)) as usize & (BUCKETS - 1)];
            other[*slot] = k;
            *slot += 1;
        }
        std::mem::swap(&mut keys, &mut other);
    }
    Some(
        keys.iter()
            .map(|&k| f64::from_bits(if k >> 63 == 1 { k & !(1 << 63) } else { !k }))
            .collect(),
    )
}

/// The sorted copy (NaN last).
fn sorted(a: &[f64]) -> Vec<f64> {
    if a.len() >= RADIX_MIN
        && let Some(v) = radix_sorted(a)
    {
        return v;
    }
    let mut v = a.to_vec();
    v.sort_by(|x, y| {
        x.partial_cmp(y)
            .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
    });
    v
}

/// The values at the given positions of the sorted sample (`ks` ascending, the sample without NaN): selection instead of a sort.
fn nth_values(a: &[f64], ks: &[usize]) -> Vec<f64> {
    let mut v = a.to_vec();
    let cmp = |x: &f64, y: &f64| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal);
    let mut out = Vec::with_capacity(ks.len());
    let mut base = 0;
    for &k in ks {
        v[base..].select_nth_unstable_by(k - base, cmp);
        out.push(v[k]);
        base = k;
    }
    out
}

/// The median.
#[must_use]
pub fn median(a: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 || a.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if n % 2 == 1 {
        nth_values(a, &[n / 2])[0]
    } else {
        let m = nth_values(a, &[n / 2 - 1, n / 2]);
        mean(&[m[0], m[1]])
    }
}

/// `numpy.percentile(a, q)` with linear interpolation, for several `q` at once with one pass of selection.
fn percentiles(a: &[f64], qs: &[f64]) -> Vec<f64> {
    let n = a.len();
    if n == 0 || a.iter().any(|v| v.is_nan()) || qs.iter().any(|q| !(0.0..=100.0).contains(q)) {
        return vec![f64::NAN; qs.len()];
    }
    let places: Vec<(usize, usize, f64)> = qs
        .iter()
        .map(|&q| {
            let virtual_index = q / 100.0 * (n as f64 - 1.0);
            let prev = virtual_index.floor();
            let i = prev as usize;
            (i, (i + 1).min(n - 1), virtual_index - prev)
        })
        .collect();
    let mut ks: Vec<usize> = places.iter().flat_map(|p| [p.0, p.1]).collect();
    ks.sort_unstable();
    ks.dedup();
    let vals = nth_values(a, &ks);
    let at = |k: usize| vals[ks.binary_search(&k).unwrap_or(0)];
    places
        .iter()
        .map(|&(i, j, gamma)| {
            let (lo, hi) = (at(i), at(j));
            let diff = hi - lo;
            if gamma >= 0.5 {
                hi - diff * (1.0 - gamma)
            } else {
                lo + diff * gamma
            }
        })
        .collect()
}

/// `numpy.percentile(a, q)` with linear interpolation.
#[must_use]
pub fn percentile(a: &[f64], q: f64) -> f64 {
    percentiles(a, &[q])[0]
}

/// `scipy.stats.moment(a, order, center)`: the central moment of the given order (about `center`, the mean by default).
#[must_use]
pub fn moment(a: &[f64], order: u32, center: Option<f64>) -> f64 {
    if a.is_empty() {
        return f64::NAN;
    }
    if order == 0 {
        return 1.0;
    }
    if order == 1 && center.is_none() {
        return 0.0;
    }
    let mut n_list = vec![order];
    let mut current = order;
    while current > 2 {
        current = if current % 2 == 1 {
            (current - 1) / 2
        } else {
            current / 2
        };
        n_list.push(current);
    }
    let m = center.unwrap_or_else(|| mean(a));
    let zero: Vec<f64> = a.iter().map(|v| v - m).collect();
    let mut s: Vec<f64> = if n_list[n_list.len() - 1] == 1 {
        zero.clone()
    } else {
        zero.iter().map(|v| v * v).collect()
    };
    if n_list.len() >= 2 {
        for &n in n_list[..n_list.len() - 1].iter().rev() {
            s = s.iter().map(|v| v * v).collect();
            if n % 2 == 1 {
                for (v, z) in s.iter_mut().zip(&zero) {
                    *v *= z;
                }
            }
        }
    }
    mean(&s)
}

fn is_degenerate(m2: f64, mean_: f64) -> bool {
    // m2 <= (resolution * mean)**2 with resolution 1e-15
    m2 <= (1e-15 * mean_).powi(2)
}

/// `scipy.stats.skew(a, bias)`.
#[must_use]
pub fn skew(a: &[f64], bias: bool) -> f64 {
    let n = a.len() as f64;
    let mean_ = mean(a);
    let m2 = moment(a, 2, None);
    let m3 = moment(a, 3, None);
    let vals = if is_degenerate(m2, mean_) {
        f64::NAN
    } else {
        m3 / m2.powf(1.5)
    };
    if !bias && n > 2.0 && !vals.is_nan() {
        ((n - 1.0) * n).sqrt() / (n - 2.0) * m3 / m2.powf(1.5)
    } else {
        vals
    }
}

/// `scipy.stats.kurtosis(a, fisher, bias)`.
#[must_use]
pub fn kurtosis(a: &[f64], fisher: bool, bias: bool) -> f64 {
    let n = a.len() as f64;
    let mean_ = mean(a);
    let m2 = moment(a, 2, None);
    let m4 = moment(a, 4, None);
    let mut vals = if is_degenerate(m2, mean_) {
        f64::NAN
    } else {
        m4 / (m2 * m2)
    };
    if !bias && n > 3.0 && !vals.is_nan() {
        let nval = 1.0 / (n - 2.0) / (n - 3.0)
            * ((n * n - 1.0) * m4 / (m2 * m2) - 3.0 * (n - 1.0).powi(2));
        vals = nval + 3.0;
    }
    if fisher { vals - 3.0 } else { vals }
}

/// The result of [`describe`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Describe {
    /// The number of observations.
    pub nobs: usize,
    /// The minimum and the maximum.
    pub minmax: (f64, f64),
    /// The mean.
    pub mean: f64,
    /// The variance (with `ddof`).
    pub variance: f64,
    /// The skewness.
    pub skewness: f64,
    /// The excess kurtosis.
    pub kurtosis: f64,
}

/// `scipy.stats.describe(a, ddof, bias)`.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn describe(a: &[f64], ddof: usize, bias: bool) -> Result<Describe> {
    if a.is_empty() {
        return Err(value_error("The input must not be empty."));
    }
    Ok(Describe {
        nobs: a.len(),
        minmax: (
            a.iter().copied().fold(f64::INFINITY, f64::min),
            a.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ),
        mean: mean(a),
        variance: var(a, ddof),
        skewness: skew(a, bias),
        kurtosis: kurtosis(a, true, bias),
    })
}

/// `scipy.stats.variation(a, ddof)`: the coefficient of variation.
#[must_use]
pub fn variation(a: &[f64], ddof: usize) -> f64 {
    let m = mean(a);
    if m == 0.0 {
        return f64::NAN;
    }
    std(a, ddof) / m
}

/// `scipy.stats.sem(a, ddof)`: the standard error of the mean.
#[must_use]
pub fn sem(a: &[f64], ddof: usize) -> f64 {
    std(a, ddof) / (a.len() as f64).sqrt()
}

/// `scipy.stats.zscore(a, ddof)`.
#[must_use]
pub fn zscore(a: &[f64], ddof: usize) -> Vec<f64> {
    let (m, s) = (mean(a), std(a, ddof));
    a.iter().map(|v| (v - m) / s).collect()
}

/// `scipy.stats.gmean(a)`: the geometric mean.
#[must_use]
pub fn gmean(a: &[f64]) -> f64 {
    if a.iter().any(|v| *v < 0.0) {
        return f64::NAN;
    }
    let logs: Vec<f64> = a.iter().map(|v| v.ln()).collect();
    mean(&logs).exp()
}

/// `scipy.stats.hmean(a)`: the harmonic mean.
#[must_use]
pub fn hmean(a: &[f64]) -> f64 {
    if a.iter().any(|v| *v < 0.0) {
        return f64::NAN;
    }
    if a.contains(&0.0) {
        return 0.0;
    }
    let inv: Vec<f64> = a.iter().map(|v| 1.0 / v).collect();
    1.0 / mean(&inv)
}

/// `scipy.stats.pmean(a, p)`: the power mean.
#[must_use]
pub fn pmean(a: &[f64], p: f64) -> f64 {
    if p == 0.0 {
        return gmean(a);
    }
    let pw: Vec<f64> = a.iter().map(|v| v.powf(p)).collect();
    mean(&pw).powf(1.0 / p)
}

/// `scipy.stats.mode(a)`: the smallest most frequent value and its count.
///
/// # Errors
/// `ValueError` for an empty sample.
pub fn mode(a: &[f64]) -> Result<(f64, usize)> {
    if a.is_empty() {
        return Err(value_error("The input must not be empty."));
    }
    let s = sorted(a);
    let (mut best, mut best_count) = (s[0], 0usize);
    let mut i = 0;
    while i < s.len() {
        let mut j = i + 1; // NaN is not equal to itself: a run of one at least
        while j < s.len() && s[j] == s[i] {
            j += 1;
        }
        if j - i > best_count {
            best = s[i];
            best_count = j - i;
        }
        i = j;
    }
    Ok((best, best_count))
}

fn limited(a: &[f64], limits: (Option<f64>, Option<f64>), inclusive: (bool, bool)) -> Vec<f64> {
    a.iter()
        .copied()
        .filter(|&v| {
            let lo = limits
                .0
                .is_none_or(|l| if inclusive.0 { v >= l } else { v > l });
            let hi = limits
                .1
                .is_none_or(|u| if inclusive.1 { v <= u } else { v < u });
            lo && hi
        })
        .collect()
}

/// `scipy.stats.tmean(a, limits, inclusive)`: the mean of the values within the limits.
///
/// # Errors
/// `ValueError` if no value is within the limits.
pub fn tmean(
    a: &[f64],
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
) -> Result<f64> {
    let v = limited(a, limits, inclusive);
    if v.is_empty() {
        return Err(value_error("No array values within given limits"));
    }
    Ok(mean(&v))
}

/// `scipy.stats.tvar(a, limits, inclusive, ddof)`.
///
/// # Errors
/// `ValueError` if no value is within the limits.
pub fn tvar(
    a: &[f64],
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    ddof: usize,
) -> Result<f64> {
    let v = limited(a, limits, inclusive);
    if v.is_empty() {
        return Err(value_error("No array values within given limits"));
    }
    Ok(var(&v, ddof))
}

/// `scipy.stats.tstd`.
///
/// # Errors
/// As [`tvar`].
pub fn tstd(
    a: &[f64],
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    ddof: usize,
) -> Result<f64> {
    tvar(a, limits, inclusive, ddof).map(f64::sqrt)
}

/// `scipy.stats.tsem`.
///
/// # Errors
/// As [`tvar`].
pub fn tsem(
    a: &[f64],
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    ddof: usize,
) -> Result<f64> {
    let v = limited(a, limits, inclusive);
    if v.is_empty() {
        return Err(value_error("No array values within given limits"));
    }
    Ok(std(&v, ddof) / (v.len() as f64).sqrt())
}

/// `scipy.stats.tmin(a, lowerlimit, inclusive)`.
#[must_use]
pub fn tmin(a: &[f64], lowerlimit: Option<f64>, inclusive: bool) -> f64 {
    limited(a, (lowerlimit, None), (inclusive, true))
        .into_iter()
        .fold(f64::INFINITY, f64::min)
}

/// `scipy.stats.tmax(a, upperlimit, inclusive)`.
#[must_use]
pub fn tmax(a: &[f64], upperlimit: Option<f64>, inclusive: bool) -> f64 {
    limited(a, (None, upperlimit), (true, inclusive))
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max)
}

/// `scipy.stats.trim_mean(a, proportiontocut)`: the mean after cutting the given fraction from each end.
///
/// # Errors
/// `ValueError` if too much is cut.
pub fn trim_mean(a: &[f64], proportiontocut: f64) -> Result<f64> {
    let n = a.len();
    let lowercut = (proportiontocut * n as f64) as usize;
    let uppercut = n - lowercut;
    if lowercut > uppercut {
        return Err(value_error("Proportion too big."));
    }
    let s = sorted(a);
    Ok(mean(&s[lowercut..uppercut]))
}

/// `scipy.stats.trimboth(a, proportiontocut)`: the sample without the extremes cut from each end.
///
/// # Errors
/// `ValueError` if too much is cut.
pub fn trimboth(a: &[f64], proportiontocut: f64) -> Result<Vec<f64>> {
    let n = a.len();
    let lowercut = (proportiontocut * n as f64) as usize;
    let uppercut = n - lowercut;
    if lowercut >= uppercut {
        return Err(value_error("Proportion too big."));
    }
    Ok(sorted(a)[lowercut..uppercut].to_vec())
}

/// `scipy.stats.iqr(a, rng, scale)`: the interquartile range (linear interpolation).
#[must_use]
pub fn iqr(a: &[f64], rng: (f64, f64), scale: f64) -> f64 {
    let p = percentiles(a, &[rng.0, rng.1]);
    (p[1] - p[0]) / scale
}

/// `scipy.stats.median_abs_deviation(x, scale)`.
#[must_use]
pub fn median_abs_deviation(x: &[f64], scale: f64) -> f64 {
    let med = median(x);
    let dev: Vec<f64> = x.iter().map(|v| (v - med).abs()).collect();
    median(&dev) / scale
}

/// The interpolation of [`scoreatpercentile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PercentileInterpolation {
    /// Linear interpolation between the neighbours.
    Fraction,
    /// The lower neighbour.
    Lower,
    /// The higher neighbour.
    Higher,
}

/// `scipy.stats.scoreatpercentile(a, per, interpolation_method)`.
///
/// # Errors
/// `ValueError` for `per` outside `[0, 100]` or an empty sample.
pub fn scoreatpercentile(a: &[f64], per: f64, method: PercentileInterpolation) -> Result<f64> {
    if a.is_empty() {
        return Err(value_error("The input must not be empty."));
    }
    if !(0.0..=100.0).contains(&per) {
        return Err(value_error("percentile must be in the range [0, 100]"));
    }
    let s = sorted(a);
    let idx = per / 100.0 * (s.len() as f64 - 1.0);
    if idx != idx.trunc() {
        match method {
            PercentileInterpolation::Lower => return Ok(s[idx.floor() as usize]),
            PercentileInterpolation::Higher => return Ok(s[idx.ceil() as usize]),
            PercentileInterpolation::Fraction => {
                let i = idx as usize;
                let (w0, w1) = ((i as f64 + 1.0) - idx, idx - i as f64);
                return Ok((s[i] * w0 + s[i + 1] * w1) / (w0 + w1));
            }
        }
    }
    Ok(s[idx as usize])
}

/// The kind of [`percentileofscore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreKind {
    /// Average of strict and weak.
    Rank,
    /// Percentage strictly below.
    Strict,
    /// Percentage at or below.
    Weak,
    /// Percentage strictly below, plus half of those equal.
    Mean,
}

/// `scipy.stats.percentileofscore(a, score, kind)`.
#[must_use]
pub fn percentileofscore(a: &[f64], score: f64, kind: ScoreKind) -> f64 {
    let n = a.len() as f64;
    if a.is_empty() {
        return f64::NAN;
    }
    let left = a.iter().filter(|v| **v < score).count() as f64;
    let right = a.iter().filter(|v| **v <= score).count() as f64;
    match kind {
        ScoreKind::Rank => (left + right + if left < right { 1.0 } else { 0.0 }) * (50.0 / n),
        ScoreKind::Strict => left / n * 100.0,
        ScoreKind::Weak => right / n * 100.0,
        ScoreKind::Mean => (left + right) / 2.0 / n * 100.0,
    }
}

/// How ties are ranked by [`rankdata`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankMethod {
    /// The average of the ranks.
    Average,
    /// The smallest rank.
    Min,
    /// The largest rank.
    Max,
    /// Consecutive ranks, no gaps between tied groups.
    Dense,
    /// Consecutive ranks in order of appearance.
    Ordinal,
}

/// `scipy.stats.rankdata(a, method)`.
#[must_use]
pub fn rankdata(a: &[f64], method: RankMethod) -> Vec<f64> {
    let n = a.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&x, &y| {
        a[x].partial_cmp(&a[y])
            .unwrap_or_else(|| a[x].is_nan().cmp(&a[y].is_nan()))
    });
    let mut ranks = vec![0.0; n];
    if method == RankMethod::Ordinal {
        for (r, &i) in idx.iter().enumerate() {
            ranks[i] = r as f64 + 1.0;
        }
        return ranks;
    }
    let mut dense = 0.0;
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && a[idx[j + 1]] == a[idx[i]] {
            j += 1;
        }
        dense += 1.0;
        let value = match method {
            RankMethod::Average => (i + j) as f64 / 2.0 + 1.0,
            RankMethod::Min => i as f64 + 1.0,
            RankMethod::Max => j as f64 + 1.0,
            RankMethod::Dense => dense,
            RankMethod::Ordinal => 0.0,
        };
        for &k in &idx[i..=j] {
            ranks[k] = value;
        }
        i = j + 1;
    }
    ranks
}

/// `scipy.stats.tiecorrect(rankvals)`: the tie correction factor for the Mann-Whitney U test and Kruskal-Wallis H test.
#[must_use]
pub fn tiecorrect(rankvals: &[f64]) -> f64 {
    let s = sorted(rankvals);
    let n = s.len() as f64;
    if n < 2.0 {
        return 1.0;
    }
    let mut cnt = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let mut j = i + 1; // NaN is not equal to itself: a run of one at least
        while j < s.len() && s[j] == s[i] {
            j += 1;
        }
        cnt.push((j - i) as f64);
        i = j;
    }
    let t: f64 = cnt.iter().map(|c| c * c * c - c).sum();
    1.0 - t / (n * n * n - n)
}

/// `scipy.stats.entropy(pk, qk, base)`: the Shannon entropy, or the relative entropy (Kullback-Leibler divergence) from `qk`.
///
/// # Errors
/// `ValueError` for `pk` and `qk` of different lengths.
pub fn entropy(pk: &[f64], qk: Option<&[f64]>, base: Option<f64>) -> Result<f64> {
    let total = sum(pk);
    let p: Vec<f64> = pk.iter().map(|v| v / total).collect();
    let mut s = match qk {
        None => {
            let t: Vec<f64> = p
                .iter()
                .map(|&v| {
                    if v > 0.0 {
                        -v * v.ln()
                    } else if v == 0.0 {
                        0.0
                    } else {
                        f64::NEG_INFINITY
                    }
                })
                .collect();
            sum(&t)
        }
        Some(qk) => {
            if qk.len() != pk.len() {
                return Err(value_error("`qk` and `pk` must have the same length."));
            }
            let qtotal = sum(qk);
            let q: Vec<f64> = qk.iter().map(|v| v / qtotal).collect();
            let t: Vec<f64> = p
                .iter()
                .zip(&q)
                .map(|(&x, &y)| sp::rel_entr(x, y))
                .collect();
            sum(&t)
        }
    };
    if let Some(b) = base {
        s /= b.ln();
    }
    Ok(s)
}

/// `scipy.stats.circmean(samples, high, low)`.
#[must_use]
pub fn circmean(samples: &[f64], high: f64, low: f64) -> f64 {
    let ang: Vec<f64> = samples
        .iter()
        .map(|v| (v - low) * 2.0 * PI / (high - low))
        .collect();
    let s = sum(&ang.iter().map(|v| v.sin()).collect::<Vec<_>>());
    let c = sum(&ang.iter().map(|v| v.cos()).collect::<Vec<_>>());
    let mut res = s.atan2(c);
    if res < 0.0 {
        res += 2.0 * PI;
    }
    res * (high - low) / 2.0 / PI + low
}

fn circ_r(samples: &[f64], high: f64, low: f64) -> f64 {
    let ang: Vec<f64> = samples
        .iter()
        .map(|v| (v - low) * 2.0 * PI / (high - low))
        .collect();
    let n = samples.len() as f64;
    let s = sum(&ang.iter().map(|v| v.sin()).collect::<Vec<_>>()) / n;
    let c = sum(&ang.iter().map(|v| v.cos()).collect::<Vec<_>>()) / n;
    s.hypot(c)
}

/// `scipy.stats.circvar(samples, high, low)`.
#[must_use]
pub fn circvar(samples: &[f64], high: f64, low: f64) -> f64 {
    1.0 - circ_r(samples, high, low).min(1.0)
}

/// `scipy.stats.circstd(samples, high, low)`.
#[must_use]
pub fn circstd(samples: &[f64], high: f64, low: f64) -> f64 {
    (high - low) / 2.0 / PI * (-2.0 * circ_r(samples, high, low).ln()).sqrt()
}

/// `scipy.stats.gstd(a, ddof)`: the geometric standard deviation.
#[must_use]
pub fn gstd(a: &[f64], ddof: usize) -> f64 {
    if a.iter().any(|v| *v <= 0.0) {
        return f64::NAN;
    }
    let logs: Vec<f64> = a.iter().map(|v| v.ln()).collect();
    std(&logs, ddof).exp()
}

/// `scipy.stats.kstat(data, n)`: the `n`-th k-statistic (`n` from 1 to 4).
///
/// # Errors
/// `ValueError` for another `n` or too few data.
pub fn kstat(data: &[f64], n: u32) -> Result<f64> {
    let len = data.len() as f64;
    if !(1..=4).contains(&n) {
        return Err(value_error("Only n=1, 2, 3, or 4 supported."));
    }
    if len < f64::from(n) {
        return Err(value_error("Data must have at least n entries"));
    }
    let s: Vec<f64> = (1..=n)
        .map(|k| sum(&data.iter().map(|v| v.powi(k as i32)).collect::<Vec<_>>()))
        .collect();
    Ok(match n {
        1 => s[0] / len,
        2 => (len * s[1] - s[0] * s[0]) / (len * (len - 1.0)),
        3 => {
            (2.0 * s[0].powi(3) - 3.0 * len * s[0] * s[1] + len * len * s[2])
                / (len * (len - 1.0) * (len - 2.0))
        }
        _ => {
            (-6.0 * s[0].powi(4) + 12.0 * len * s[0] * s[0] * s[1]
                - 3.0 * len * (len - 1.0) * s[1] * s[1]
                - 4.0 * len * (len + 1.0) * s[0] * s[2]
                + len * len * (len + 1.0) * s[3])
                / (len * (len - 1.0) * (len - 2.0) * (len - 3.0))
        }
    })
}

#[cfg(test)]
mod radix_tests {
    use super::*;

    fn stable(a: &[f64]) -> Vec<f64> {
        let mut v = a.to_vec();
        v.sort_by(|x, y| {
            x.partial_cmp(y)
                .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
        });
        v
    }

    fn same(x: &[f64], y: &[f64]) {
        assert_eq!(x.len(), y.len());
        for (p, q) in x.iter().zip(y) {
            assert_eq!(p.to_bits(), q.to_bits());
        }
    }

    #[test]
    fn radix_sort_equals_the_stable_sort() {
        let mut state = 12345_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        for &n in &[0_usize, 1, 2, 1023, 1024, 1025, 5000, 100_000] {
            // spread values, with ties, both signs, subnormals, infinities and (positive) zeros
            let a: Vec<f64> = (0..n)
                .map(|_| match next() % 9 {
                    0 => 0.0,
                    1 => f64::INFINITY,
                    2 => f64::NEG_INFINITY,
                    3 => f64::MIN_POSITIVE / 4.0,
                    4 => (next() % 20) as f64 - 10.0,
                    5 => -f64::from_bits(next() % (1 << 52)),
                    _ => (next() as f64 / (1_u64 << 40) as f64 - 4096.0) * 1e-3,
                })
                .collect();
            match radix_sorted(&a) {
                Some(r) => same(&r, &stable(&a)),
                None => assert!(n < 1),
            }
            same(&sorted(&a), &stable(&a));
            // all equal, already sorted, reversed
            let eq = vec![3.5; n];
            same(&sorted(&eq), &eq);
            let mut up = a.clone();
            up.sort_by(f64::total_cmp);
            same(&sorted(&up), &stable(&up));
            up.reverse();
            same(&sorted(&up), &stable(&up));
            // negative zero and NaN take the comparison sort, with its order of equal values
            let mut z = a.clone();
            if n > 3 {
                z[1] = -0.0;
                z[n / 2] = 0.0;
                assert!(radix_sorted(&z).is_none());
                same(&sorted(&z), &stable(&z));
                z[2] = f64::NAN;
                same(&sorted(&z), &stable(&z));
            }
        }
    }
}
