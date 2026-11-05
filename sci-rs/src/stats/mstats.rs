//! `scipy.stats.mstats`: statistics of masked arrays. A masked value is left out of every statistic (pairs are left out when either
//! member is masked); the trimming and winsorizing functions return masked arrays. The arrays are treated as flat sequences.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use num_rs::ma::MaskedArray;
use num_rs::ndarray::NdArray;

use super::describe as d;
use super::discrete::{Binom, FrozenDiscrete};
use super::dist::{Beta, Frozen, StudentT};
use super::tests as t;
use super::tests::{Alternative, LinregressResult, TTest, TestResult};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The unmasked values, in order.
fn compress(a: &MaskedArray<f64>) -> Vec<f64> {
    a.compressed().to_vec()
}

/// The pairs where neither value is masked.
fn pairs(x: &MaskedArray<f64>, y: &MaskedArray<f64>) -> Result<(Vec<f64>, Vec<f64>)> {
    if x.size() != y.size() {
        return Err(value_error("the arrays must have the same size"));
    }
    let (xd, yd) = (x.data().to_vec(), y.data().to_vec());
    let (xm, ym) = (x.getmaskarray().to_vec(), y.getmaskarray().to_vec());
    let keep: Vec<usize> = (0..xd.len()).filter(|&i| !xm[i] && !ym[i]).collect();
    Ok((
        keep.iter().map(|&i| xd[i]).collect(),
        keep.iter().map(|&i| yd[i]).collect(),
    ))
}

fn build(data: Vec<f64>, mask: Vec<bool>, shape: &[usize]) -> Result<MaskedArray<f64>> {
    let any = mask.iter().any(|m| *m);
    MaskedArray::new(
        NdArray::from_vec(data, shape)?,
        if any {
            Some(NdArray::from_vec(mask, shape)?)
        } else {
            None
        },
    )
}

/// The data, the mask and the shape of an array.
fn parts(a: &MaskedArray<f64>) -> (Vec<f64>, Vec<bool>, Vec<usize>) {
    (
        a.data().to_vec(),
        a.getmaskarray().to_vec(),
        a.shape().to_vec(),
    )
}

// ---------------------------------------------------------------------------------------------------------------------
// statistics of the unmasked values

/// `mstats.gmean(a)`.
#[must_use]
pub fn gmean(a: &MaskedArray<f64>) -> f64 {
    d::gmean(&compress(a))
}

/// `mstats.hmean(a)`.
#[must_use]
pub fn hmean(a: &MaskedArray<f64>) -> f64 {
    d::hmean(&compress(a))
}

/// `mstats.skew(a, bias)`.
#[must_use]
pub fn skew(a: &MaskedArray<f64>, bias: bool) -> f64 {
    d::skew(&compress(a), bias)
}

/// `mstats.kurtosis(a, fisher, bias)`.
#[must_use]
pub fn kurtosis(a: &MaskedArray<f64>, fisher: bool, bias: bool) -> f64 {
    d::kurtosis(&compress(a), fisher, bias)
}

/// `mstats.moment(a, moment)`: the central moment.
#[must_use]
pub fn moment(a: &MaskedArray<f64>, order: u32) -> f64 {
    d::moment(&compress(a), order, None)
}

/// `mstats.variation(a)`.
#[must_use]
pub fn variation(a: &MaskedArray<f64>, ddof: usize) -> f64 {
    d::variation(&compress(a), ddof)
}

/// `mstats.sem(a, ddof)`.
#[must_use]
pub fn sem(a: &MaskedArray<f64>, ddof: usize) -> f64 {
    d::sem(&compress(a), ddof)
}

/// `mstats.tmean(a, limits, inclusive)`.
///
/// # Errors
/// `ValueError` if no value is within the limits.
pub fn tmean(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
) -> Result<f64> {
    d::tmean(&compress(a), limits, inclusive)
}

/// `mstats.tvar(a, limits, inclusive, ddof)`.
///
/// # Errors
/// `ValueError` if no value is within the limits.
pub fn tvar(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    ddof: usize,
) -> Result<f64> {
    d::tvar(&compress(a), limits, inclusive, ddof)
}

/// `mstats.tsem(a, limits, inclusive, ddof)`.
///
/// # Errors
/// `ValueError` if no value is within the limits.
pub fn tsem(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    ddof: usize,
) -> Result<f64> {
    d::tsem(&compress(a), limits, inclusive, ddof)
}

/// `mstats.tmin(a, lowerlimit, inclusive)`.
#[must_use]
pub fn tmin(a: &MaskedArray<f64>, lowerlimit: Option<f64>, inclusive: bool) -> f64 {
    d::tmin(&compress(a), lowerlimit, inclusive)
}

/// `mstats.tmax(a, upperlimit, inclusive)`.
#[must_use]
pub fn tmax(a: &MaskedArray<f64>, upperlimit: Option<f64>, inclusive: bool) -> f64 {
    d::tmax(&compress(a), upperlimit, inclusive)
}

/// `mstats.pearsonr(x, y)`.
///
/// # Errors
/// As [`t::pearsonr`].
pub fn pearsonr(x: &MaskedArray<f64>, y: &MaskedArray<f64>) -> Result<TestResult> {
    let (a, b) = pairs(x, y)?;
    t::pearsonr(&a, &b)
}

/// `mstats.linregress(x, y)`.
///
/// # Errors
/// As [`t::linregress`].
pub fn linregress(x: &MaskedArray<f64>, y: &MaskedArray<f64>) -> Result<LinregressResult> {
    let (a, b) = pairs(x, y)?;
    t::linregress(&a, &b)
}

/// `mstats.pointbiserialr(x, y)`.
///
/// # Errors
/// As [`t::pointbiserialr`].
pub fn pointbiserialr(x: &MaskedArray<f64>, y: &MaskedArray<f64>) -> Result<TestResult> {
    let (a, b) = pairs(x, y)?;
    t::pointbiserialr(&a, &b)
}

/// `mstats.ttest_1samp(a, popmean, alternative)` (also `ttest_onesamp`).
///
/// # Errors
/// As [`t::ttest_1samp`].
pub fn ttest_1samp(a: &MaskedArray<f64>, popmean: f64, alternative: Alternative) -> Result<TTest> {
    t::ttest_1samp(&compress(a), popmean, alternative)
}

/// `mstats.ttest_ind(a, b, equal_var, alternative)`.
///
/// # Errors
/// As [`t::ttest_ind`].
pub fn ttest_ind(
    a: &MaskedArray<f64>,
    b: &MaskedArray<f64>,
    equal_var: bool,
    alternative: Alternative,
) -> Result<TTest> {
    t::ttest_ind(&compress(a), &compress(b), equal_var, alternative)
}

/// `mstats.ttest_rel(a, b, alternative)`.
///
/// # Errors
/// As [`t::ttest_rel`].
pub fn ttest_rel(
    a: &MaskedArray<f64>,
    b: &MaskedArray<f64>,
    alternative: Alternative,
) -> Result<TTest> {
    // SciPy divides by the number of unmasked values of `a` alone (not of the pairs), and so do we
    let (x, y) = pairs(a, b)?;
    if x.is_empty() {
        return Err(value_error("no pairs without a masked value"));
    }
    let n = compress(a).len() as f64;
    let diffs: Vec<f64> = x.iter().zip(&y).map(|(p, q)| p - q).collect();
    let df = n - 1.0;
    let t = d::mean(&diffs) / (d::var(&diffs, 1) / n).sqrt();
    let dist = Frozen::new(StudentT { df }, 0.0, 1.0);
    let pvalue = match alternative {
        Alternative::TwoSided => 2.0 * dist.sf(t.abs()),
        Alternative::Less => dist.cdf(t),
        Alternative::Greater => dist.sf(t),
    };
    Ok(TTest {
        statistic: t,
        pvalue,
        df,
    })
}

/// `mstats.skewtest(a)`.
///
/// # Errors
/// As [`t::skewtest`].
pub fn skewtest(a: &MaskedArray<f64>) -> Result<TestResult> {
    t::skewtest(&compress(a))
}

/// `mstats.kurtosistest(a)`.
///
/// # Errors
/// As [`t::kurtosistest`].
pub fn kurtosistest(a: &MaskedArray<f64>) -> Result<TestResult> {
    t::kurtosistest(&compress(a))
}

/// `mstats.normaltest(a)`.
///
/// # Errors
/// As [`t::normaltest`].
pub fn normaltest(a: &MaskedArray<f64>) -> Result<TestResult> {
    t::normaltest(&compress(a))
}

/// `mstats.kruskal(*args)` (also `kruskalwallis`).
///
/// # Errors
/// As [`t::kruskal`].
pub fn kruskal(groups: &[&MaskedArray<f64>]) -> Result<TestResult> {
    let g: Vec<Vec<f64>> = groups.iter().map(|a| compress(a)).collect();
    let r: Vec<&[f64]> = g.iter().map(Vec::as_slice).collect();
    t::kruskal(&r)
}

/// `mstats.f_oneway(*args)`.
///
/// # Errors
/// As [`t::f_oneway`].
pub fn f_oneway(groups: &[&MaskedArray<f64>]) -> Result<TestResult> {
    let g: Vec<Vec<f64>> = groups.iter().map(|a| compress(a)).collect();
    let r: Vec<&[f64]> = g.iter().map(Vec::as_slice).collect();
    t::f_oneway(&r)
}

// ---------------------------------------------------------------------------------------------------------------------
// trimming and winsorizing

fn check_proportion(p: Option<f64>, which: &str) -> Result<()> {
    if let Some(v) = p
        && !(0.0..=1.0).contains(&v)
    {
        return Err(value_error(format!(
            "The proportion to cut from the {which} should be between 0. and 1.(got {v})"
        )));
    }
    Ok(())
}

/// numpy's round (half to even).
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// The indices of the data, ascending, with the masked ones last (`MaskedArray.argsort`).
fn argsort_masked(data: &[f64], mask: &[bool]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..data.len()).collect();
    idx.sort_by(|&i, &j| match (mask[i], mask[j]) {
        (false, false) => data[i].total_cmp(&data[j]),
        (true, true) => std::cmp::Ordering::Equal,
        (false, true) => std::cmp::Ordering::Less,
        (true, false) => std::cmp::Ordering::Greater,
    });
    idx
}

/// `mstats.trima(a, limits, inclusive)`: masks the values outside the limits.
///
/// # Errors
/// None for valid input.
pub fn trima(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
) -> Result<MaskedArray<f64>> {
    let (data, mut mask, shape) = parts(a);
    for (v, m) in data.iter().zip(mask.iter_mut()) {
        if let Some(lo) = limits.0
            && if inclusive.0 { *v < lo } else { *v <= lo }
        {
            *m = true;
        }
        if let Some(hi) = limits.1
            && if inclusive.1 { *v > hi } else { *v >= hi }
        {
            *m = true;
        }
    }
    build(data, mask, &shape)
}

/// `mstats.trimr(a, limits, inclusive)`: masks the given proportions of the smallest and largest values.
///
/// # Errors
/// `ValueError` for a proportion outside `[0, 1]`.
pub fn trimr(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
) -> Result<MaskedArray<f64>> {
    check_proportion(limits.0, "beginning")?;
    check_proportion(limits.1, "end")?;
    let (data, mut mask, shape) = parts(a);
    let n = mask.iter().filter(|m| !**m).count() as f64;
    let idx = argsort_masked(&data, &mask);
    if let Some(lo) = limits.0
        && lo != 0.0
    {
        let k = if inclusive.0 {
            (lo * n) as usize
        } else {
            round_even(lo * n) as usize
        };
        for &i in &idx[..k.min(idx.len())] {
            mask[i] = true;
        }
    }
    if let Some(up) = limits.1 {
        let cut = if inclusive.1 {
            (n * up) as usize
        } else {
            round_even(n * up) as usize
        };
        let start = (n as usize).saturating_sub(cut);
        for &i in &idx[start.min(idx.len())..] {
            mask[i] = true;
        }
    }
    build(data, mask, &shape)
}

/// `mstats.trimtail(data, proportiontocut, tail, inclusive)`; `left` selects the lower tail.
///
/// # Errors
/// As [`trimr`].
pub fn trimtail(
    a: &MaskedArray<f64>,
    proportiontocut: f64,
    left: bool,
    inclusive: (bool, bool),
) -> Result<MaskedArray<f64>> {
    let limits = if left {
        (Some(proportiontocut), None)
    } else {
        (None, Some(proportiontocut))
    };
    trimr(a, limits, inclusive)
}

/// `mstats.trimboth(data, proportiontocut, inclusive)`.
///
/// # Errors
/// As [`trimr`].
pub fn trimboth(
    a: &MaskedArray<f64>,
    proportiontocut: f64,
    inclusive: (bool, bool),
) -> Result<MaskedArray<f64>> {
    trimr(a, (Some(proportiontocut), Some(proportiontocut)), inclusive)
}

/// `mstats.trim(a, limits, inclusive, relative)`.
///
/// # Errors
/// As [`trimr`] or [`trima`].
pub fn trim(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    relative: bool,
) -> Result<MaskedArray<f64>> {
    if relative {
        trimr(a, limits, inclusive)
    } else {
        trima(a, limits, inclusive)
    }
}

fn trimmed(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    relative: bool,
) -> Result<Vec<f64>> {
    Ok(compress(&trim(a, limits, inclusive, relative)?))
}

/// `mstats.trimmed_mean(a, limits, inclusive, relative)`.
///
/// # Errors
/// As [`trim`].
pub fn trimmed_mean(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    relative: bool,
) -> Result<f64> {
    Ok(d::mean(&trimmed(a, limits, inclusive, relative)?))
}

/// `mstats.trimmed_var(a, limits, inclusive, relative, ddof)`.
///
/// # Errors
/// As [`trim`].
pub fn trimmed_var(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    relative: bool,
    ddof: usize,
) -> Result<f64> {
    Ok(d::var(&trimmed(a, limits, inclusive, relative)?, ddof))
}

/// `mstats.trimmed_std(a, limits, inclusive, relative, ddof)`.
///
/// # Errors
/// As [`trim`].
pub fn trimmed_std(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
    relative: bool,
    ddof: usize,
) -> Result<f64> {
    Ok(d::var(&trimmed(a, limits, inclusive, relative)?, ddof).sqrt())
}

/// The winsorizing of `mstats.winsorize` (and, with its quirk that masked entries at the tail are overwritten and unmasked, of
/// `trimmed_stde`): the data and the mask after setting the cut tails to the nearest kept values.
fn winsorized(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
) -> Result<(Vec<f64>, Vec<bool>, Vec<usize>)> {
    check_proportion(limits.0, "beginning")?;
    check_proportion(limits.1, "end")?;
    let (mut data, mut mask, shape) = parts(a);
    let n = mask.iter().filter(|m| !**m).count() as f64;
    let idx = argsort_masked(&data, &mask);
    if let Some(lo) = limits.0
        && lo != 0.0
    {
        let k = if inclusive.0 {
            (lo * n) as usize
        } else {
            round_even(lo * n) as usize
        };
        let fill = data[idx[k.min(idx.len() - 1)]];
        for &i in &idx[..k.min(idx.len())] {
            data[i] = fill;
            mask[i] = false;
        }
    }
    if let Some(up) = limits.1 {
        let cut = if inclusive.1 {
            (n * up) as usize
        } else {
            round_even(n * up) as usize
        };
        let start = (n as usize).saturating_sub(cut);
        if start >= 1 {
            let fill = data[idx[start - 1]];
            for &i in &idx[start.min(idx.len())..] {
                data[i] = fill;
                mask[i] = false;
            }
        }
    }
    Ok((data, mask, shape))
}

/// `mstats.winsorize(a, limits, inclusive)`.
///
/// # Errors
/// `ValueError` for a proportion outside `[0, 1]`.
pub fn winsorize(
    a: &MaskedArray<f64>,
    limits: (Option<f64>, Option<f64>),
    inclusive: (bool, bool),
) -> Result<MaskedArray<f64>> {
    let (data, mask, shape) = winsorized(a, limits, inclusive)?;
    build(data, mask, &shape)
}

/// `mstats.trimmed_stde(a, limits, inclusive)`: the standard error of the trimmed mean.
///
/// # Errors
/// `ValueError` for a proportion outside `[0, 1]`.
pub fn trimmed_stde(
    a: &MaskedArray<f64>,
    limits: (f64, f64),
    inclusive: (bool, bool),
) -> Result<f64> {
    let (data, mask, _) = winsorized(a, (Some(limits.0), Some(limits.1)), inclusive)?;
    let kept: Vec<f64> = data
        .iter()
        .zip(&mask)
        .filter(|(_, m)| !**m)
        .map(|(v, _)| *v)
        .collect();
    let winstd = d::var(&kept, 1).sqrt();
    Ok(winstd / ((1.0 - limits.0 - limits.1) * (data.len() as f64).sqrt()))
}

/// `mstats.trimmed_mean_ci(data, limits, inclusive, alpha)`: the confidence limits of the trimmed mean.
///
/// # Errors
/// As [`trimr`].
pub fn trimmed_mean_ci(
    a: &MaskedArray<f64>,
    limits: (f64, f64),
    inclusive: (bool, bool),
    alpha: f64,
) -> Result<(f64, f64)> {
    let tr = trimr(a, (Some(limits.0), Some(limits.1)), inclusive)?;
    let kept = compress(&tr);
    let tmean = d::mean(&kept);
    let stde = trimmed_stde(a, limits, inclusive)?;
    let df = kept.len() as f64 - 1.0;
    let tppf = Frozen::new(StudentT { df }, 0.0, 1.0).ppf(1.0 - alpha / 2.0);
    Ok((tmean - tppf * stde, tmean + tppf * stde))
}

// ---------------------------------------------------------------------------------------------------------------------
// quantiles and positions

/// `mstats.msign(x)`: the sign, with masked values as 0.
#[must_use]
pub fn msign(x: &MaskedArray<f64>) -> Vec<f64> {
    let (data, mask, _) = parts(x);
    data.iter()
        .zip(&mask)
        .map(|(v, m)| if *m || *v == 0.0 { 0.0 } else { v.signum() })
        .collect()
}

/// `mstats.idealfourths(data)`: the lower and upper quartiles by the ideal fourths.
#[must_use]
pub fn idealfourths(data: &MaskedArray<f64>) -> (f64, f64) {
    let mut x = compress(data);
    x.sort_by(f64::total_cmp);
    let n = x.len();
    if n < 3 {
        return (f64::NAN, f64::NAN);
    }
    let v = n as f64 / 4.0 + 5.0 / 12.0;
    let (j, h) = (v.floor() as usize, v - v.floor());
    let qlo = (1.0 - h) * x[j - 1] + h * x[j];
    let k = n - j;
    let qup = (1.0 - h) * x[k] + h * x[k - 1];
    (qlo, qup)
}

/// `mstats.plotting_positions(data, alpha, beta)` (also `meppf`): the plotting position of each value, masked where the data are.
///
/// # Errors
/// None for valid input.
pub fn plotting_positions(
    data: &MaskedArray<f64>,
    alpha: f64,
    beta: f64,
) -> Result<MaskedArray<f64>> {
    let (v, mask, shape) = parts(data);
    let n = mask.iter().filter(|m| !**m).count();
    let idx = argsort_masked(&v, &mask);
    let mut out = vec![0.0; v.len()];
    for (rank, &i) in idx.iter().take(n).enumerate() {
        out[i] = ((rank + 1) as f64 - alpha) / (n as f64 + 1.0 - alpha - beta);
    }
    build(out, mask, &shape)
}

/// `mstats.mquantiles(a, prob, alphap, betap)`.
#[must_use]
pub fn mquantiles(a: &MaskedArray<f64>, prob: &[f64], alphap: f64, betap: f64) -> Vec<f64> {
    let mut x = compress(a);
    x.sort_by(f64::total_cmp);
    let n = x.len();
    if n == 0 {
        return vec![f64::NAN; prob.len()];
    }
    if n == 1 {
        return vec![x[0]; prob.len()];
    }
    prob.iter()
        .map(|&p| {
            let m = alphap + p * (1.0 - alphap - betap);
            let aleph = n as f64 * p + m;
            let k = aleph.clamp(1.0, (n - 1) as f64).floor() as usize;
            let gamma = (aleph - k as f64).clamp(0.0, 1.0);
            (1.0 - gamma) * x[k - 1] + gamma * x[k]
        })
        .collect()
}

/// `mstats.hdquantiles(data, prob)`: the Harrell-Davis quantile estimates.
#[must_use]
pub fn hdquantiles(data: &MaskedArray<f64>, prob: &[f64]) -> Vec<f64> {
    hd(data, prob).0
}

/// `mstats.hdquantiles(data, prob, var=True)`: the estimates and their variances.
#[must_use]
pub fn hdquantiles_var(data: &MaskedArray<f64>, prob: &[f64]) -> (Vec<f64>, Vec<f64>) {
    hd(data, prob)
}

fn hd(data: &MaskedArray<f64>, prob: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut x = compress(data);
    x.sort_by(f64::total_cmp);
    let n = x.len();
    if n < 2 {
        return (vec![f64::NAN; prob.len()], vec![f64::NAN; prob.len()]);
    }
    let v: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let (mut mean, mut var) = (Vec::new(), Vec::new());
    for &p in prob {
        let beta = Frozen::new(
            Beta {
                a: (n as f64 + 1.0) * p,
                b: (n as f64 + 1.0) * (1.0 - p),
            },
            0.0,
            1.0,
        );
        let cdf: Vec<f64> = v.iter().map(|&t| beta.cdf(t)).collect();
        let w: Vec<f64> = cdf.windows(2).map(|c| c[1] - c[0]).collect();
        let m: f64 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let s: f64 = w.iter().zip(&x).map(|(a, b)| a * (b - m).powi(2)).sum();
        let (m, s) = if p == 0.0 {
            (x[0], f64::NAN)
        } else if p == 1.0 {
            (x[n - 1], f64::NAN)
        } else {
            (m, s)
        };
        mean.push(m);
        var.push(s);
    }
    (mean, var)
}

/// `mstats.hdmedian(data)`: the Harrell-Davis median.
#[must_use]
pub fn hdmedian(data: &MaskedArray<f64>) -> f64 {
    hd(data, &[0.5]).0[0]
}

/// `mstats.hdquantiles_sd(data, prob)`: the jackknife standard errors of the Harrell-Davis estimates.
#[must_use]
pub fn hdquantiles_sd(data: &MaskedArray<f64>, prob: &[f64]) -> Vec<f64> {
    let mut x = compress(data);
    x.sort_by(f64::total_cmp);
    let n = x.len();
    if n < 2 {
        return vec![f64::NAN; prob.len()];
    }
    let vv: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    prob.iter()
        .map(|&p| {
            let beta = Frozen::new(
                Beta {
                    a: n as f64 * p,
                    b: n as f64 * (1.0 - p),
                },
                0.0,
                1.0,
            );
            let cdf: Vec<f64> = vv.iter().map(|&t| beta.cdf(t)).collect();
            let w: Vec<f64> = cdf.windows(2).map(|c| c[1] - c[0]).collect();
            let mut mx = vec![0.0; n];
            let mut acc = 0.0;
            for i in 0..n - 1 {
                acc += w[i] * x[i];
                mx[i + 1] = acc;
            }
            let mut acc = 0.0;
            for i in (0..n - 1).rev() {
                acc += w[i] * x[i + 1];
                mx[i] += acc;
            }
            (d::var(&mx, 0) * (n - 1) as f64).sqrt()
        })
        .collect()
}

/// `mstats.mjci(data, prob)`: the Maritz-Jarrett estimate of the standard error of the quantiles.
#[must_use]
pub fn mjci(data: &MaskedArray<f64>, prob: &[f64]) -> Vec<f64> {
    let mut x = compress(data);
    x.sort_by(f64::total_cmp);
    let n = x.len();
    let xs: Vec<f64> = (1..=n).map(|i| i as f64 / n as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|v| v - 1.0 / n as f64).collect();
    prob.iter()
        .map(|&p| {
            let m = (p * n as f64 + 0.5) as i64 as f64;
            let beta = Frozen::new(
                Beta {
                    a: m - 1.0,
                    b: n as f64 - m,
                },
                0.0,
                1.0,
            );
            let c1: f64 = (0..n)
                .map(|i| (beta.cdf(xs[i]) - beta.cdf(ys[i])) * x[i])
                .sum();
            let c2: f64 = (0..n)
                .map(|i| (beta.cdf(xs[i]) - beta.cdf(ys[i])) * x[i] * x[i])
                .sum();
            (c2 - c1 * c1).sqrt()
        })
        .collect()
}

/// `mstats.median_cihs(data, alpha)`: the Hettmansperger-Sheather confidence interval of the median.
#[must_use]
pub fn median_cihs(data: &MaskedArray<f64>, alpha: f64) -> (f64, f64) {
    let mut x = compress(data);
    x.sort_by(f64::total_cmp);
    let n = x.len();
    let alpha = alpha.min(1.0 - alpha);
    let bin = FrozenDiscrete::new(
        Binom {
            n: n as f64,
            p: 0.5,
        },
        0.0,
    );
    let mut k = bin.ppf(alpha / 2.0) as i64;
    let prob = |k: i64| bin.cdf((n as i64 - k) as f64) - bin.cdf((k - 1) as f64);
    let mut gk = prob(k);
    if gk < 1.0 - alpha {
        k -= 1;
        gk = prob(k);
    }
    let gkk = bin.cdf((n as i64 - k - 1) as f64) - bin.cdf(k as f64);
    let i = (gk - 1.0 + alpha) / (gk - gkk);
    let kf = k as f64;
    let lambda = (n as f64 - kf) * i / (kf + (n as f64 - 2.0 * kf) * i);
    let ku = k as usize;
    (
        lambda * x[ku] + (1.0 - lambda) * x[ku - 1],
        lambda * x[n - ku - 1] + (1.0 - lambda) * x[n - ku],
    )
}

/// `mstats.find_repeats(arr)`: the repeated values (ascending) and how many times each occurs.
#[must_use]
pub fn find_repeats(arr: &MaskedArray<f64>) -> (Vec<f64>, Vec<usize>) {
    let mut x = compress(arr);
    x.sort_by(f64::total_cmp);
    let (mut vals, mut counts) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < x.len() {
        let mut j = i;
        while j < x.len() && x[j] == x[i] {
            j += 1;
        }
        if j - i > 1 {
            vals.push(x[i]);
            counts.push(j - i);
        }
        i = j;
    }
    (vals, counts)
}

/// `mstats.count_tied_groups(x, use_missing)`: for each size of a group of ties, how many groups there are (ascending by size).
#[must_use]
pub fn count_tied_groups(x: &MaskedArray<f64>, use_missing: bool) -> Vec<(usize, usize)> {
    let nmasked = x.getmaskarray().to_vec().iter().filter(|m| **m).count();
    let (_, counts) = find_repeats(x);
    let mut table: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    if !counts.is_empty() {
        for c in &counts {
            *table.entry(*c).or_insert(0) += 1;
        }
    }
    if nmasked > 0 && use_missing {
        *table.entry(nmasked).or_insert(0) += 1;
    }
    table.into_iter().collect()
}

/// The mean and standard deviation SciPy uses to standardise by a masked array: the correction for `ddof` is applied with the length
/// of the whole array, masked values included.
fn standardiser(compare: &MaskedArray<f64>, ddof: usize) -> (f64, f64) {
    let kept = compress(compare);
    let total = compare.size() as f64;
    let var = d::var(&kept, 0) * total / (total - ddof as f64);
    (d::mean(&kept), var.sqrt())
}

/// `mstats.zscore(a, ddof)`: the standard scores, masked where the data are.
///
/// # Errors
/// None for valid input.
pub fn zscore(a: &MaskedArray<f64>, ddof: usize) -> Result<MaskedArray<f64>> {
    zmap(a, a, ddof)
}

/// `mstats.zmap(scores, compare, ddof)`.
///
/// # Errors
/// None for valid input.
pub fn zmap(
    scores: &MaskedArray<f64>,
    compare: &MaskedArray<f64>,
    ddof: usize,
) -> Result<MaskedArray<f64>> {
    let (v, mask, shape) = parts(scores);
    let (m, s) = standardiser(compare, ddof);
    build(v.iter().map(|x| (x - m) / s).collect(), mask, &shape)
}

// ---------------------------------------------------------------------------------------------------------------------
// the tests that SciPy's masked versions pass on to the ordinary ones (after dropping the masked values or pairs)

/// `mstats.brunnermunzel(x, y, alternative, distribution)`.
///
/// # Errors
/// As [`super::more::brunnermunzel`].
pub fn brunnermunzel(
    x: &MaskedArray<f64>,
    y: &MaskedArray<f64>,
    alternative: Alternative,
    normal: bool,
) -> Result<TestResult> {
    super::more::brunnermunzel(&compress(x), &compress(y), alternative, normal)
}

/// `mstats.chisquare(f_obs, f_exp, ddof)`: the expected frequencies are dropped where either array is masked.
///
/// # Errors
/// As [`t::chisquare`].
pub fn chisquare(
    f_obs: &MaskedArray<f64>,
    f_exp: Option<&MaskedArray<f64>>,
    ddof: usize,
) -> Result<TestResult> {
    match f_exp {
        None => t::chisquare(&compress(f_obs), None, ddof),
        Some(e) => {
            let (a, b) = pairs(f_obs, e)?;
            t::chisquare(&a, Some(&b), ddof)
        }
    }
}

/// `mstats.kendalltau(x, y)`: Kendall's tau of the pairs with neither value masked.
///
/// # Errors
/// As [`t::kendalltau`].
pub fn kendalltau(x: &MaskedArray<f64>, y: &MaskedArray<f64>) -> Result<TestResult> {
    let (a, b) = pairs(x, y)?;
    t::kendalltau(&a, &b)
}

/// `mstats.spearmanr(x, y)`: Spearman's rho of the pairs with neither value masked.
///
/// # Errors
/// As [`t::spearmanr`].
pub fn spearmanr(x: &MaskedArray<f64>, y: &MaskedArray<f64>) -> Result<TestResult> {
    let (a, b) = pairs(x, y)?;
    t::spearmanr(&a, &b)
}

/// `mstats.mannwhitneyu(x, y, use_continuity)`.
///
/// # Errors
/// As [`t::mannwhitneyu`].
pub fn mannwhitneyu(
    x: &MaskedArray<f64>,
    y: &MaskedArray<f64>,
    use_continuity: bool,
) -> Result<TestResult> {
    t::mannwhitneyu(
        &compress(x),
        &compress(y),
        Alternative::TwoSided,
        use_continuity,
    )
}

/// `mstats.ks_1samp(x, cdf)` (also `mstats.kstest(x, cdf)`).
///
/// # Errors
/// As [`super::ks::ks_1samp`].
pub fn ks_1samp(
    x: &MaskedArray<f64>,
    cdf: impl Fn(f64) -> f64,
    method: super::ks::KsMethod,
) -> Result<TestResult> {
    super::ks::ks_1samp(&compress(x), cdf, method)
}

/// `mstats.kstest(data, cdf)`, the one-sample form.
///
/// # Errors
/// As [`super::ks::ks_1samp`].
pub fn kstest(
    x: &MaskedArray<f64>,
    cdf: impl Fn(f64) -> f64,
    method: super::ks::KsMethod,
) -> Result<TestResult> {
    ks_1samp(x, cdf, method)
}

/// `mstats.ks_2samp(data1, data2)`.
///
/// # Errors
/// As [`super::ks::ks_2samp`].
pub fn ks_2samp(
    data1: &MaskedArray<f64>,
    data2: &MaskedArray<f64>,
    method: super::ks::KsMethod,
) -> Result<TestResult> {
    super::ks::ks_2samp(&compress(data1), &compress(data2), method)
}

/// `mstats.ks_twosamp(data1, data2)`, the old name of [`ks_2samp`].
///
/// # Errors
/// As [`super::ks::ks_2samp`].
pub fn ks_twosamp(
    data1: &MaskedArray<f64>,
    data2: &MaskedArray<f64>,
    method: super::ks::KsMethod,
) -> Result<TestResult> {
    ks_2samp(data1, data2, method)
}

/// `mstats.mode(a)`: the smallest most frequent unmasked value and its count.
///
/// # Errors
/// `ValueError` when every value is masked.
pub fn mode(a: &MaskedArray<f64>) -> Result<(f64, usize)> {
    d::mode(&compress(a))
}

/// `mstats.rankdata(data, use_missing)`: average ranks of the unmasked values; the masked ones get 0, or the middle rank
/// `(n + 1) / 2` of the unmasked values when `use_missing` is set.
#[must_use]
pub fn rankdata(data: &MaskedArray<f64>, use_missing: bool) -> Vec<f64> {
    let (values, mask, _) = parts(data);
    let live: Vec<f64> = values
        .iter()
        .zip(&mask)
        .filter(|(_, m)| !**m)
        .map(|(v, _)| *v)
        .collect();
    let ranks = d::rankdata(&live, d::RankMethod::Average);
    let fill = if use_missing {
        (live.len() as f64 + 1.0) / 2.0
    } else {
        0.0
    };
    let mut it = ranks.into_iter();
    mask.iter()
        .map(|m| {
            if *m {
                fill
            } else {
                it.next().unwrap_or(f64::NAN)
            }
        })
        .collect()
}

/// `mstats.argstoarray(*args)`: the sequences as the rows of one masked array, padded with masked values to the longest.
///
/// # Errors
/// `ValueError` for no sequences.
pub fn argstoarray(args: &[&MaskedArray<f64>]) -> Result<MaskedArray<f64>> {
    if args.is_empty() {
        return Err(value_error("at least one sequence is required"));
    }
    let rows: Vec<(Vec<f64>, Vec<bool>)> = args
        .iter()
        .map(|a| {
            let (v, m, _) = parts(a);
            (v, m)
        })
        .collect();
    let width = rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
    let (mut data, mut mask) = (Vec::new(), Vec::new());
    for (v, m) in &rows {
        for j in 0..width {
            data.push(v.get(j).copied().unwrap_or(0.0));
            mask.push(m.get(j).copied().unwrap_or(true));
        }
    }
    build(data, mask, &[rows.len(), width])
}

/// `mstats.theilslopes(y, x, alpha)` on the pairs with neither value masked.
///
/// # Errors
/// As [`t::theilslopes`].
pub fn theilslopes(
    y: &MaskedArray<f64>,
    x: &MaskedArray<f64>,
    alpha: f64,
) -> Result<t::TheilSlopes> {
    let (b, a) = pairs(y, x)?;
    t::theilslopes(&b, Some(&a), alpha)
}

/// `mstats.siegelslopes(y, x)` on the pairs with neither value masked.
///
/// # Errors
/// As [`t::siegelslopes`].
pub fn siegelslopes(y: &MaskedArray<f64>, x: &MaskedArray<f64>) -> Result<(f64, f64)> {
    let (b, a) = pairs(y, x)?;
    t::siegelslopes(&b, Some(&a))
}

// ---------------------------------------------------------------------------------------------------------------------
// the remaining masked statistics

fn median_of(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// The result of [`describe`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaskedDescribe {
    /// The number of unmasked values.
    pub nobs: usize,
    /// The minimum and maximum.
    pub minmax: (f64, f64),
    /// The mean.
    pub mean: f64,
    /// The variance with `ddof`.
    pub variance: f64,
    /// The skewness.
    pub skewness: f64,
    /// The excess kurtosis.
    pub kurtosis: f64,
}

/// `mstats.describe(a, ddof, bias)`.
#[must_use]
pub fn describe(a: &MaskedArray<f64>, ddof: usize, bias: bool) -> MaskedDescribe {
    let x = compress(a);
    MaskedDescribe {
        nobs: x.len(),
        minmax: (
            x.iter().copied().fold(f64::INFINITY, f64::min),
            x.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ),
        mean: d::mean(&x),
        variance: d::var(&x, ddof),
        skewness: d::skew(&x, bias),
        kurtosis: d::kurtosis(&x, true, bias),
    }
}

/// `mstats.scoreatpercentile(data, per, limit, alphap, betap)`: values outside the open interval `limit` are ignored.
///
/// # Errors
/// `ValueError` unless `0 <= per <= 100`.
pub fn scoreatpercentile(
    data: &MaskedArray<f64>,
    per: f64,
    limit: Option<(f64, f64)>,
    alphap: f64,
    betap: f64,
) -> Result<f64> {
    if !(0.0..=100.0).contains(&per) {
        return Err(value_error("The percentile should be between 0. and 100."));
    }
    let kept: Vec<f64> = compress(data)
        .into_iter()
        .filter(|v| limit.is_none_or(|(lo, hi)| lo < *v && *v < hi))
        .collect();
    let m = build(kept.clone(), vec![false; kept.len()], &[kept.len()])?;
    Ok(mquantiles(&m, &[per / 100.0], alphap, betap)[0])
}

/// `mstats.friedmanchisquare(*args)` for groups of the same length: the columns with a masked value are dropped.
///
/// # Errors
/// `ValueError` for fewer than three groups or groups of different lengths.
pub fn friedmanchisquare(groups: &[&MaskedArray<f64>]) -> Result<TestResult> {
    let k = groups.len();
    if k < 3 {
        return Err(value_error(format!(
            "Less than 3 groups ({k}): the Friedman test is NOT appropriate."
        )));
    }
    let cols: Vec<(Vec<f64>, Vec<bool>)> = groups
        .iter()
        .map(|g| {
            let (v, m, _) = parts(g);
            (v, m)
        })
        .collect();
    let n_all = cols[0].0.len();
    if cols.iter().any(|c| c.0.len() != n_all) {
        return Err(value_error("the groups must have the same length"));
    }
    let keep: Vec<usize> = (0..n_all)
        .filter(|&j| cols.iter().all(|c| !c.1[j]))
        .collect();
    let n = keep.len();
    let (mut rank_sums, mut tie_term) = (vec![0.0; k], 0.0);
    for &j in &keep {
        let col: Vec<f64> = cols.iter().map(|c| c.0[j]).collect();
        let ranks = d::rankdata(&col, d::RankMethod::Average);
        for (s, r) in rank_sums.iter_mut().zip(&ranks) {
            *s += r;
        }
        let mut sorted = col.clone();
        sorted.sort_by(f64::total_cmp);
        let mut i = 0;
        while i < k {
            let mut e = i;
            while e < k && sorted[e] == sorted[i] {
                e += 1;
            }
            let c = (e - i) as f64;
            if c > 1.0 {
                tie_term += c * c * c - c;
            }
            i = e;
        }
    }
    let (nf, kf) = (n as f64, k as f64);
    let tie_correction = 1.0 - tie_term / (nf * (kf * kf * kf - kf));
    let ssbg: f64 = rank_sums
        .iter()
        .map(|s| (s - nf * (kf + 1.0) / 2.0).powi(2))
        .sum();
    let chisq = ssbg * 12.0 / (nf * kf * (kf + 1.0)) / tie_correction;
    Ok(TestResult {
        statistic: chisq,
        pvalue: Frozen::new(super::dist::Chi2 { df: kf - 1.0 }, 0.0, 1.0).sf(chisq),
    })
}

/// `mstats.obrientransform(*args)`: the O'Brien transformed groups (each padded with masked values to the longest, returned as the
/// columns of the result).
///
/// # Errors
/// `ValueError` when the transform does not preserve the variance (a group of fewer than three values).
pub fn obrientransform(groups: &[&MaskedArray<f64>]) -> Result<Vec<Vec<Option<f64>>>> {
    let width = groups.iter().map(|g| g.size()).max().unwrap_or(0);
    let mut out = Vec::new();
    for g in groups {
        let (v, m, _) = parts(g);
        let live: Vec<f64> = v
            .iter()
            .zip(&m)
            .filter(|(_, mk)| !**mk)
            .map(|(x, _)| *x)
            .collect();
        let n = live.len() as f64;
        let mean = d::mean(&live);
        let var = d::var(&live, 1);
        let t: Vec<f64> = live
            .iter()
            .map(|x| {
                ((n - 1.5) * n * (x - mean).powi(2) - 0.5 * var * (n - 1.0))
                    / ((n - 1.0) * (n - 2.0))
            })
            .collect();
        if (d::mean(&t) - var).abs() > 1e-5 + 1e-8 * var.abs() {
            return Err(value_error("Lack of convergence in obrientransform."));
        }
        let mut it = t.into_iter();
        let col: Vec<Option<f64>> = (0..width)
            .map(|j| {
                if j < v.len() && !m[j] {
                    it.next()
                } else {
                    None
                }
            })
            .collect();
        out.push(col);
    }
    Ok(out)
}

/// `mstats.sen_seasonal_slopes(x)` for a masked `n x m` array: the median slope of every season (column) and overall.
///
/// # Errors
/// `ValueError` unless `x` is two-dimensional.
pub fn sen_seasonal_slopes(x: &MaskedArray<f64>) -> Result<(Vec<f64>, f64)> {
    let (v, m, shape) = parts(x);
    if shape.len() != 2 {
        return Err(value_error("x must be two-dimensional"));
    }
    let (n, cols) = (shape[0], shape[1]);
    let mut per_season: Vec<Vec<f64>> = vec![Vec::new(); cols];
    for i in 0..n {
        for r in i + 1..n {
            for j in 0..cols {
                if !m[r * cols + j] && !m[i * cols + j] {
                    per_season[j].push((v[r * cols + j] - v[i * cols + j]) / (r - i) as f64);
                }
            }
        }
    }
    let all: Vec<f64> = per_season.iter().flatten().copied().collect();
    Ok((
        per_season.iter().map(|s| median_of(s)).collect(),
        median_of(&all),
    ))
}

/// The result of [`kendalltau_seasonal`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeasonalTau {
    /// Kendall's tau of every season.
    pub seasonal_tau: Vec<f64>,
    /// The global tau.
    pub global_tau: f64,
    /// The global tau with the alternative denominator.
    pub global_tau_alt: f64,
    /// The p-value of every season.
    pub seasonal_pvalue: Vec<f64>,
    /// The global p-value, seasons independent.
    pub global_pvalue_indep: f64,
    /// The global p-value, seasons dependent.
    pub global_pvalue_dep: f64,
    /// The total chi-square.
    pub chi2_total: f64,
    /// The chi-square of the trend.
    pub chi2_trend: f64,
}

fn sgn(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `mstats.kendalltau_seasonal(x)` for a masked `n x m` array (years by seasons).
///
/// # Errors
/// `ValueError` unless `x` is two-dimensional.
pub fn kendalltau_seasonal(x: &MaskedArray<f64>) -> Result<SeasonalTau> {
    let (v, mk, shape) = parts(x);
    if shape.len() != 2 {
        return Err(value_error("x must be two-dimensional"));
    }
    let (n, m) = (shape[0], shape[1]);
    let live = |i: usize, j: usize| !mk[i * m + j];
    let val = |i: usize, j: usize| v[i * m + j];
    let n_p: Vec<f64> = (0..m)
        .map(|j| (0..n).filter(|&i| live(i, j)).count() as f64)
        .collect();
    let mut s_szn = vec![0.0; m];
    for i in 0..n {
        for r in i..n {
            for j in 0..m {
                if live(r, j) && live(i, j) {
                    s_szn[j] += sgn(val(r, j) - val(i, j));
                }
            }
        }
    }
    let s_tot: f64 = s_szn.iter().sum();
    let n_tot: f64 = n_p.iter().sum();
    let all_live: Vec<f64> = compress(x);
    let tie_corr = |vals: &[f64]| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(f64::total_cmp);
        let (mut i, mut acc) = (0, 0.0);
        while i < s.len() {
            let mut e = i;
            while e < s.len() && s[e] == s[i] {
                e += 1;
            }
            let c = (e - i) as f64;
            if c > 1.0 {
                acc += c * (c - 1.0);
            }
            i = e;
        }
        acc
    };
    let corr_ties = tie_corr(&all_live);
    let denom_tot = (n_tot * (n_tot - 1.0) * (n_tot * (n_tot - 1.0) - corr_ties)).sqrt() / 2.0;
    // ranks of each season with the missing values at the middle rank
    let mut ranks = vec![0.0; n * m];
    for j in 0..m {
        let col: Vec<f64> = (0..n).filter(|&i| live(i, j)).map(|i| val(i, j)).collect();
        let r = d::rankdata(&col, d::RankMethod::Average);
        let fill = (col.len() as f64 + 1.0) / 2.0;
        let mut it = r.into_iter();
        for i in 0..n {
            ranks[i * m + j] = if live(i, j) {
                it.next().unwrap_or(0.0)
            } else {
                fill
            };
        }
    }
    let mut covmat = vec![vec![0.0; m]; m];
    let mut denom_szn = vec![0.0; m];
    for j in 0..m {
        let col_j: Vec<f64> = (0..n).filter(|&i| live(i, j)).map(|i| val(i, j)).collect();
        let corr_j = tie_corr(&col_j);
        let cmb = n_p[j] * (n_p[j] - 1.0);
        for k in j..m {
            let mut kk = 0.0;
            for i in 0..n {
                for r in i..n {
                    if live(r, j) && live(i, j) && live(r, k) && live(i, k) {
                        kk += sgn((val(r, j) - val(i, j)) * (val(r, k) - val(i, k)));
                    }
                }
            }
            let rr: f64 = (0..n).map(|i| ranks[i * m + j] * ranks[i * m + k]).sum();
            covmat[j][k] = (kk + 4.0 * rr - n as f64 * (n_p[j] + 1.0) * (n_p[k] + 1.0)) / 3.0;
            covmat[k][j] = covmat[j][k];
        }
        denom_szn[j] = (cmb * (cmb - corr_j)).sqrt() / 2.0;
    }
    let var_szn: Vec<f64> = (0..m).map(|j| covmat[j][j]).collect();
    let z_szn: Vec<f64> = (0..m)
        .map(|j| sgn(s_szn[j]) * (s_szn[j].abs() - 1.0) / var_szn[j].sqrt())
        .collect();
    let z_ind = sgn(s_tot) * (s_tot.abs() - 1.0) / var_szn.iter().sum::<f64>().sqrt();
    let z_dep = sgn(s_tot) * (s_tot.abs() - 1.0) / covmat.iter().flatten().sum::<f64>().sqrt();
    let erfc = |z: f64| crate::special::erfc(z.abs() / 2.0_f64.sqrt());
    Ok(SeasonalTau {
        seasonal_tau: (0..m).map(|j| s_szn[j] / denom_szn[j]).collect(),
        global_tau: s_tot / denom_tot,
        global_tau_alt: s_tot / denom_szn.iter().sum::<f64>(),
        seasonal_pvalue: z_szn.iter().map(|z| erfc(*z)).collect(),
        global_pvalue_indep: erfc(z_ind),
        global_pvalue_dep: erfc(z_dep),
        chi2_total: z_szn.iter().map(|z| z * z).sum(),
        chi2_trend: m as f64 * (z_szn.iter().sum::<f64>() / m as f64).powi(2),
    })
}

/// The McKean-Schrader estimate of the standard error of the median of the unmasked values (`mstats.stde_median`).
fn stde_median(data: &MaskedArray<f64>) -> f64 {
    let mut x = compress(data);
    x.sort_by(f64::total_cmp);
    let n = x.len() as f64;
    let z = 2.575_829_303_548_900_4;
    let k = ((n + 1.0) / 2.0 - z * (n / 4.0).sqrt()).round_ties_even() as usize;
    (x[x.len() - k] - x[k - 1]) / (2.0 * z)
}

/// `mstats.compare_medians_ms(group_1, group_2)`: the approximate p-value of equal medians (Mood-type test with the McKean-Schrader
/// standard errors).
#[must_use]
pub fn compare_medians_ms(group_1: &MaskedArray<f64>, group_2: &MaskedArray<f64>) -> f64 {
    let (m1, m2) = (median_of(&compress(group_1)), median_of(&compress(group_2)));
    let (s1, s2) = (stde_median(group_1), stde_median(group_2));
    let w = (m1 - m2).abs() / (s1 * s1 + s2 * s2).sqrt();
    1.0 - Frozen::new(super::dist::Norm, 0.0, 1.0).cdf(w)
}

/// `mstats.mquantiles_cimj(data, prob, alpha)`: confidence limits for the quantiles (Maritz-Jarrett).
#[must_use]
pub fn mquantiles_cimj(data: &MaskedArray<f64>, prob: &[f64], alpha: f64) -> (Vec<f64>, Vec<f64>) {
    let alpha = alpha.min(1.0 - alpha);
    let z = Frozen::new(super::dist::Norm, 0.0, 1.0).ppf(1.0 - alpha / 2.0);
    let xq = mquantiles(data, prob, 0.0, 0.0);
    let smj = mjci(data, prob);
    (
        xq.iter().zip(&smj).map(|(q, s)| q - z * s).collect(),
        xq.iter().zip(&smj).map(|(q, s)| q + z * s).collect(),
    )
}

/// `mstats.rsh(data, points)`: the Rosenblatt-Parzen-type density estimate with a rectangular kernel of bandwidth from the ideal
/// fourths (evaluated at the data when `points` is `None`).
#[must_use]
pub fn rsh(data: &MaskedArray<f64>, points: Option<&[f64]>) -> Vec<f64> {
    let x = compress(data);
    let pts: Vec<f64> = points.map_or_else(|| x.clone(), <[f64]>::to_vec);
    let n = x.len() as f64;
    let r = idealfourths(data);
    let h = 1.2 * (r.1 - r.0) / n.powf(0.2);
    pts.iter()
        .map(|p| {
            let nhi = x.iter().filter(|v| **v <= p + h).count() as f64;
            let nlo = x.iter().filter(|v| **v < p - h).count() as f64;
            (nhi - nlo) / (2.0 * n * h)
        })
        .collect()
}
