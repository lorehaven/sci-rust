//! Linear time-invariant systems: partial fractions (`unique_roots`, `residue`, `residuez`, `invres`, `invresz`), `iirdesign`,
//! `zpk2ss`, `ss2zpk`, `abcd_normalize`, `cont2discrete`, and frequency responses (`freqresp`, `bode`, `dfreqresp`, `dbode`).

#![allow(clippy::needless_range_loop, clippy::assign_op_pattern)]

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::ndarray::NdArray;

use super::design::{StateSpace, ss2tf, tf2ss};
use super::iir::{BandType, FilterType, Wn, Zpk, iirfilter_zpk, roots, tf2zpk, zpk2tf};
use super::order::{buttord, cheb1ord, cheb2ord, ellipord};
use crate::{ErrorKind, NumError, Result};

type C = Complex<f64>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn c(re: f64, im: f64) -> C {
    Complex { re, im }
}

fn cabs(z: C) -> f64 {
    z.re.hypot(z.im)
}

// ---------------------------------------------------------------------------------------------------------------------
// complex polynomials, highest power first, as numpy does them

fn pmul(a: &[C], b: &[C]) -> Vec<C> {
    let mut out = vec![c(0.0, 0.0); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = out[i + j] + *x * *y;
        }
    }
    out
}

/// `numpy.polyadd`: aligned at the constant term.
fn padd(a: &[C], b: &[C]) -> Vec<C> {
    let n = a.len().max(b.len());
    let mut out = vec![c(0.0, 0.0); n];
    for (i, x) in a.iter().enumerate() {
        out[n - a.len() + i] = out[n - a.len() + i] + *x;
    }
    for (i, x) in b.iter().enumerate() {
        out[n - b.len() + i] = out[n - b.len() + i] + *x;
    }
    out
}

fn psub(a: &[C], b: &[C]) -> Vec<C> {
    let neg: Vec<C> = b.iter().map(|z| c(-z.re, -z.im)).collect();
    padd(a, &neg)
}

fn pval(p: &[C], x: C) -> C {
    p.iter().fold(c(0.0, 0.0), |acc, co| acc * x + *co)
}

/// `numpy.polydiv`: quotient and remainder (the remainder without leading zeros, within `allclose` of zero).
fn pdiv(u: &[C], v: &[C]) -> (Vec<C>, Vec<C>) {
    let (m, n) = (u.len() - 1, v.len() - 1);
    let scale = c(1.0, 0.0) / v[0];
    let mut q = vec![c(0.0, 0.0); (m + 1).saturating_sub(n).max(1)];
    let mut r = u.to_vec();
    if m >= n {
        for k in 0..=m - n {
            let d = scale * r[k];
            q[k] = d;
            for t in 0..=n {
                r[k + t] = r[k + t] - d * v[t];
            }
        }
    }
    while r.len() > 1 && cabs(r[0]) <= 1e-8 {
        r.remove(0);
    }
    (q, r)
}

fn cplx(v: &[f64]) -> Vec<C> {
    v.iter().map(|x| c(*x, 0.0)).collect()
}

/// How `unique_roots` combines the roots of a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RootReduce {
    /// The smallest (by real part, then imaginary).
    Min,
    /// The largest.
    Max,
    /// The mean.
    #[default]
    Avg,
}

fn reduce(group: &[C], how: RootReduce) -> C {
    match how {
        RootReduce::Avg => {
            let s = group.iter().fold(c(0.0, 0.0), |a, z| a + *z);
            c(s.re / group.len() as f64, s.im / group.len() as f64)
        }
        RootReduce::Min => {
            group.iter().copied().fold(
                group[0],
                |a, z| if (z.re, z.im) < (a.re, a.im) { z } else { a },
            )
        }
        RootReduce::Max => {
            group.iter().copied().fold(
                group[0],
                |a, z| if (z.re, z.im) > (a.re, a.im) { z } else { a },
            )
        }
    }
}

/// `scipy.signal.unique_roots(p, tol, rtype)`: the distinct roots (within `tol`) and their multiplicities.
#[must_use]
pub fn unique_roots(p: &[C], tol: f64, rtype: RootReduce) -> (Vec<C>, Vec<usize>) {
    let mut used = vec![false; p.len()];
    let (mut unique, mut mult) = (Vec::new(), Vec::new());
    for i in 0..p.len() {
        if used[i] {
            continue;
        }
        let group: Vec<usize> = (0..p.len())
            .filter(|&j| !used[j] && cabs(p[j] - p[i]) <= tol)
            .collect();
        let values: Vec<C> = group.iter().map(|&j| p[j]).collect();
        unique.push(reduce(&values, rtype));
        mult.push(group.len());
        for j in group {
            used[j] = true;
        }
    }
    (unique, mult)
}

/// Sorts by modulus (stably), as `_cmplx_sort`.
fn cmplx_sort(p: &[C]) -> (Vec<C>, Vec<usize>) {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&i, &j| cabs(p[i]).total_cmp(&cabs(p[j])));
    (idx.iter().map(|&i| p[i]).collect(), idx)
}

fn compute_factors(roots_: &[C], mult: &[usize], include_powers: bool) -> (Vec<Vec<C>>, Vec<C>) {
    let mut current = vec![c(1.0, 0.0)];
    let mut suffixes = vec![current.clone()];
    for k in (1..roots_.len()).rev() {
        let monomial = [c(1.0, 0.0), c(-roots_[k].re, -roots_[k].im)];
        for _ in 0..mult[k] {
            current = pmul(&current, &monomial);
        }
        suffixes.push(current.clone());
    }
    suffixes.reverse();
    let mut factors = Vec::new();
    current = vec![c(1.0, 0.0)];
    for (k, pole) in roots_.iter().enumerate() {
        let monomial = [c(1.0, 0.0), c(-pole.re, -pole.im)];
        let mut block = Vec::new();
        for i in 0..mult[k] {
            if i == 0 || include_powers {
                block.push(pmul(&current, &suffixes[k]));
            }
            current = pmul(&current, &monomial);
        }
        block.reverse();
        factors.extend(block);
    }
    (factors, current)
}

fn compute_residues(poles: &[C], mult: &[usize], numerator: &[C]) -> Vec<C> {
    let (factors, _) = compute_factors(poles, mult, false);
    let mut residues = Vec::new();
    for (k, pole) in poles.iter().enumerate() {
        if mult[k] == 1 {
            residues.push(pval(numerator, *pole) / pval(&factors[k], *pole));
        } else {
            let mut numer = numerator.to_vec();
            let monomial = [c(1.0, 0.0), c(-pole.re, -pole.im)];
            let (factor, d) = pdiv(&factors[k], &monomial);
            let mut block = Vec::new();
            for _ in 0..mult[k] {
                let (q, n) = pdiv(&numer, &monomial);
                numer = q;
                let r = n[0] / d[0];
                let scaled: Vec<C> = factor.iter().map(|f| r * *f).collect();
                numer = psub(&numer, &scaled);
                block.push(r);
            }
            block.reverse();
            residues.extend(block);
        }
    }
    residues
}

fn trim_front(v: &[f64]) -> Vec<f64> {
    let s = v.iter().position(|x| *x != 0.0).unwrap_or(v.len());
    v[s..].to_vec()
}

fn trim_back(v: &[f64]) -> Vec<f64> {
    let e = v.iter().rposition(|x| *x != 0.0).map_or(0, |i| i + 1);
    v[..e].to_vec()
}

/// The partial-fraction expansion of `residue`: the residues, the poles and the direct terms.
pub type PartialFractions = (Vec<C>, Vec<C>, Vec<f64>);

/// `scipy.signal.residue(b, a, tol, rtype)`: the partial-fraction expansion of `b(s) / a(s)`.
///
/// # Errors
/// `ValueError` for a zero denominator.
pub fn residue(b: &[f64], a: &[f64], tol: f64, rtype: RootReduce) -> Result<PartialFractions> {
    let (b, a) = (trim_front(b), trim_front(a));
    if a.is_empty() {
        return Err(value_error("Denominator `a` is zero."));
    }
    let mut poles = roots(&a)?;
    if b.is_empty() {
        return Ok((
            vec![c(0.0, 0.0); poles.len()],
            cmplx_sort(&poles).0,
            Vec::new(),
        ));
    }
    let (k, rem) = if b.len() < a.len() {
        (Vec::new(), cplx(&b))
    } else {
        let (q, r) = pdiv(&cplx(&b), &cplx(&a));
        (q.iter().map(|z| z.re).collect(), r)
    };
    let (unique, mult) = unique_roots(&poles, tol, rtype);
    let (unique, order) = cmplx_sort(&unique);
    let mult: Vec<usize> = order.iter().map(|&i| mult[i]).collect();
    let residues = compute_residues(&unique, &mult, &rem);
    let mut index = 0;
    for (pole, m) in unique.iter().zip(&mult) {
        for slot in &mut poles[index..index + m] {
            *slot = *pole;
        }
        index += m;
    }
    Ok((
        residues
            .iter()
            .map(|r| c(r.re / a[0], r.im / a[0]))
            .collect(),
        poles,
        k,
    ))
}

/// `scipy.signal.residuez(b, a, tol, rtype)`: the partial-fraction expansion of `b(z) / a(z)` in powers of `z^-1`.
///
/// # Errors
/// `ValueError` for a zero denominator or a zero first coefficient.
pub fn residuez(b: &[f64], a: &[f64], tol: f64, rtype: RootReduce) -> Result<PartialFractions> {
    let (b, a) = (trim_back(b), trim_back(a));
    if a.is_empty() {
        return Err(value_error("Denominator `a` is zero."));
    }
    if a[0] == 0.0 {
        return Err(value_error(
            "First coefficient of determinant `a` must be non-zero.",
        ));
    }
    let mut poles = roots(&a)?;
    if b.is_empty() {
        return Ok((
            vec![c(0.0, 0.0); poles.len()],
            cmplx_sort(&poles).0,
            Vec::new(),
        ));
    }
    let b_rev: Vec<f64> = b.iter().rev().copied().collect();
    let a_rev: Vec<f64> = a.iter().rev().copied().collect();
    let (k_rev, rem) = if b_rev.len() < a_rev.len() {
        (Vec::new(), cplx(&b_rev))
    } else {
        let (q, r) = pdiv(&cplx(&b_rev), &cplx(&a_rev));
        (q.iter().map(|z| z.re).collect::<Vec<f64>>(), r)
    };
    let (unique, mult) = unique_roots(&poles, tol, rtype);
    let (unique, order) = cmplx_sort(&unique);
    let mult: Vec<usize> = order.iter().map(|&i| mult[i]).collect();
    let inv: Vec<C> = unique.iter().map(|p| c(1.0, 0.0) / *p).collect();
    let mut residues = compute_residues(&inv, &mult, &rem);
    let mut index = 0;
    let mut powers = vec![0i32; residues.len()];
    for (pole, m) in unique.iter().zip(&mult) {
        for t in 0..*m {
            poles[index + t] = *pole;
            powers[index + t] = 1 + t as i32;
        }
        index += m;
    }
    for (i, r) in residues.iter_mut().enumerate() {
        let neg = c(-poles[i].re, -poles[i].im);
        let mut pw = c(1.0, 0.0);
        for _ in 0..powers[i] {
            pw = pw * neg;
        }
        *r = *r * pw;
        *r = c(r.re / a_rev[0], r.im / a_rev[0]);
    }
    Ok((residues, poles, k_rev.into_iter().rev().collect()))
}

fn group_poles(poles: &[C], tol: f64, rtype: RootReduce) -> (Vec<C>, Vec<usize>) {
    let (mut unique, mut mult) = (Vec::new(), Vec::new());
    let mut pole = poles[0];
    let mut block = vec![pole];
    for p in &poles[1..] {
        if cabs(*p - pole) <= tol {
            block.push(pole);
        } else {
            unique.push(reduce(&block, rtype));
            mult.push(block.len());
            pole = *p;
            block = vec![pole];
        }
    }
    unique.push(reduce(&block, rtype));
    mult.push(block.len());
    (unique, mult)
}

/// `scipy.signal.invres(r, p, k, tol, rtype)`: the polynomials `(b, a)` of a partial-fraction expansion.
///
/// # Errors
/// `ValueError` for no poles.
pub fn invres(
    r: &[C],
    p: &[C],
    k: &[f64],
    tol: f64,
    rtype: RootReduce,
) -> Result<(Vec<C>, Vec<C>)> {
    if p.is_empty() {
        return Err(value_error("no poles"));
    }
    let k = trim_front(k);
    let (unique, mult) = group_poles(p, tol, rtype);
    let (factors, denominator) = compute_factors(&unique, &mult, true);
    let mut numerator = if k.is_empty() {
        vec![c(0.0, 0.0)]
    } else {
        pmul(&cplx(&k), &denominator)
    };
    for (res, factor) in r.iter().zip(&factors) {
        let scaled: Vec<C> = factor.iter().map(|f| *res * *f).collect();
        numerator = padd(&numerator, &scaled);
    }
    Ok((numerator, denominator))
}

/// `scipy.signal.invresz(r, p, k, tol, rtype)`: the polynomials in `z^-1` of a partial-fraction expansion.
///
/// # Errors
/// `ValueError` for no poles.
pub fn invresz(
    r: &[C],
    p: &[C],
    k: &[f64],
    tol: f64,
    rtype: RootReduce,
) -> Result<(Vec<C>, Vec<C>)> {
    if p.is_empty() {
        return Err(value_error("no poles"));
    }
    let k = trim_back(k);
    let (unique, mult) = group_poles(p, tol, rtype);
    let (factors, denominator) = compute_factors(&unique, &mult, true);
    let rev = |v: &[C]| -> Vec<C> { v.iter().rev().copied().collect() };
    let mut numerator = if k.is_empty() {
        vec![c(0.0, 0.0)]
    } else {
        let kr: Vec<f64> = k.iter().rev().copied().collect();
        pmul(&cplx(&kr), &rev(&denominator))
    };
    for (res, factor) in r.iter().zip(&factors) {
        let scaled: Vec<C> = rev(factor).iter().map(|f| *res * *f).collect();
        numerator = padd(&numerator, &scaled);
    }
    Ok((rev(&numerator), denominator))
}

// ---------------------------------------------------------------------------------------------------------------------
// IIR design from specifications

/// The family of `iirdesign` (the ones that have an order selection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesignFamily {
    /// Butterworth.
    Butter,
    /// Chebyshev type I.
    Cheby1,
    /// Chebyshev type II.
    Cheby2,
    /// Elliptic.
    Ellip,
}

/// `scipy.signal.iirdesign(wp, ws, gpass, gstop, analog, ftype, output='zpk', fs)`.
///
/// # Errors
/// `ValueError` for edges that are not one or two positive values of equal count, below Nyquist when digital, or a band that is
/// not strictly inside (or around) the stop band.
pub fn iirdesign_zpk(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    ftype: DesignFamily,
    fs: Option<f64>,
) -> Result<Zpk> {
    if wp.len() != ws.len() || !(1..=2).contains(&wp.len()) {
        return Err(value_error(
            "wp and ws must have one or two elements each, and the same shape",
        ));
    }
    if wp.iter().chain(ws).any(|v| *v <= 0.0) {
        return Err(value_error("Values for wp, ws must be greater than 0"));
    }
    if !analog {
        let nyq = fs.map_or(1.0, |f| f / 2.0);
        if wp.iter().chain(ws).any(|v| *v >= nyq) {
            return Err(value_error(
                "Values for wp, ws must be less than the Nyquist frequency",
            ));
        }
    }
    if wp.len() == 2 && !((ws[0] < wp[0] && wp[1] < ws[1]) || (wp[0] < ws[0] && ws[1] < wp[1])) {
        return Err(value_error(
            "Passband must lie strictly inside stopband or vice versa",
        ));
    }
    let mut band_type = 2 * (wp.len() - 1) + 1;
    if wp[0] >= ws[0] {
        band_type += 1;
    }
    let btype = match band_type {
        1 => BandType::Lowpass,
        2 => BandType::Highpass,
        3 => BandType::Bandstop,
        _ => BandType::Bandpass,
    };
    let (n, wn) = match ftype {
        DesignFamily::Butter => buttord(wp, ws, gpass, gstop, analog, fs)?,
        DesignFamily::Cheby1 => cheb1ord(wp, ws, gpass, gstop, analog, fs)?,
        DesignFamily::Cheby2 => cheb2ord(wp, ws, gpass, gstop, analog, fs)?,
        DesignFamily::Ellip => ellipord(wp, ws, gpass, gstop, analog, fs)?,
    };
    let wn = if wn.len() == 1 {
        Wn::One(wn[0])
    } else {
        Wn::Two(wn[0], wn[1])
    };
    let filter = match ftype {
        DesignFamily::Butter => FilterType::Butter,
        DesignFamily::Cheby1 => FilterType::Cheby1(gpass),
        DesignFamily::Cheby2 => FilterType::Cheby2(gstop),
        DesignFamily::Ellip => FilterType::Ellip(gpass, gstop),
    };
    iirfilter_zpk(n, wn, btype, analog, filter, fs)
}

/// `scipy.signal.iirdesign(...)` with `output='ba'`.
///
/// # Errors
/// As [`iirdesign_zpk`].
pub fn iirdesign(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    ftype: DesignFamily,
    fs: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    Ok(zpk2tf(&iirdesign_zpk(
        wp, ws, gpass, gstop, analog, ftype, fs,
    )?))
}

// ---------------------------------------------------------------------------------------------------------------------
// state space

/// `scipy.signal.zpk2ss(z, p, k)`.
///
/// # Errors
/// As [`tf2ss`].
pub fn zpk2ss(f: &Zpk) -> Result<StateSpace> {
    let (num, den) = zpk2tf(f);
    tf2ss(&num, &den)
}

/// `scipy.signal.ss2zpk(A, B, C, D)` for one input and one output.
///
/// # Errors
/// As [`ss2tf`] and [`tf2zpk`].
pub fn ss2zpk(s: &StateSpace) -> Result<Zpk> {
    let (num, den) = ss2tf(s)?;
    tf2zpk(&num, &den)
}

/// The four matrices of a state-space system.
pub type Abcd = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

/// `scipy.signal.abcd_normalize(A, B, C, D)`: the missing matrices become zeros of the sizes the others imply.
///
/// # Errors
/// `ValueError` if a dimension cannot be determined or the shapes disagree.
pub fn abcd_normalize(
    a: Option<&[Vec<f64>]>,
    b: Option<&[Vec<f64>]>,
    c_: Option<&[Vec<f64>]>,
    d: Option<&[Vec<f64>]>,
) -> Result<Abcd> {
    if a.is_none() && b.is_none() && c_.is_none() {
        return Err(value_error(
            "Dimension n is undefined for parameters A = B = C = None!",
        ));
    }
    if b.is_none() && d.is_none() {
        return Err(value_error(
            "Dimension p is undefined for parameters B = D = None!",
        ));
    }
    if c_.is_none() && d.is_none() {
        return Err(value_error(
            "Dimension q is undefined for parameters C = D = None!",
        ));
    }
    let shape =
        |m: Option<&[Vec<f64>]>| m.map_or((0, 0), |m| (m.len(), m.first().map_or(0, Vec::len)));
    let (sa, sb, sc, sd) = (shape(a), shape(b), shape(c_), shape(d));
    let first = |x: usize, y: usize, z: usize| {
        if x != 0 {
            x
        } else if y != 0 {
            y
        } else {
            z
        }
    };
    let n = first(sa.0, sb.0, sc.1);
    let p = if sb.1 != 0 { sb.1 } else { sd.1 };
    let q = if sc.0 != 0 { sc.0 } else { sd.0 };
    let fill =
        |m: Option<&[Vec<f64>]>, rows: usize, cols: usize, name: &str| -> Result<Vec<Vec<f64>>> {
            match m {
                Some(m) if !m.is_empty() => {
                    if m.len() != rows || m[0].len() != cols {
                        return Err(value_error(format!(
                            "Parameter {name} has shape ({}, {}) but should be ({rows}, {cols})!",
                            m.len(),
                            m[0].len()
                        )));
                    }
                    Ok(m.to_vec())
                }
                _ => Ok(vec![vec![0.0; cols]; rows]),
            }
        };
    Ok((
        fill(a, n, n, "A")?,
        fill(b, n, p, "B")?,
        fill(c_, q, n, "C")?,
        fill(d, q, p, "D")?,
    ))
}

fn nd(m: &[Vec<f64>]) -> Result<NdArray<f64>> {
    let (r, cc) = (m.len(), m.first().map_or(0, Vec::len));
    NdArray::from_vec(m.iter().flatten().copied().collect(), &[r, cc])
}

fn unnd(a: &NdArray<f64>) -> Vec<Vec<f64>> {
    let s = a.shape();
    a.to_vec()
        .chunks(s[1].max(1))
        .map(<[f64]>::to_vec)
        .collect()
}

/// The method of [`cont2discrete`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DiscreteMethod {
    /// Zero-order hold.
    Zoh,
    /// First-order hold (triangle hold).
    Foh,
    /// Impulse invariance (strictly proper systems only).
    Impulse,
    /// Generalised bilinear transformation with parameter `alpha` in `[0, 1]`.
    Gbt(f64),
    /// Bilinear (Tustin): `Gbt(0.5)`.
    Bilinear,
    /// Forward Euler: `Gbt(0)`.
    Euler,
    /// Backward difference: `Gbt(1)`.
    BackwardDiff,
}

/// `scipy.signal.cont2discrete((A, B, C, D), dt, method)` for one input and one output.
///
/// # Errors
/// `ValueError` for `alpha` outside `[0, 1]` or the impulse method on a system with feed-through; `LinAlgError` for a singular
/// system.
pub fn cont2discrete(s: &StateSpace, dt: f64, method: DiscreteMethod) -> Result<StateSpace> {
    let n = s.a.len();
    let alpha = match method {
        DiscreteMethod::Gbt(a) => Some(a),
        DiscreteMethod::Bilinear => Some(0.5),
        DiscreteMethod::Euler => Some(0.0),
        DiscreteMethod::BackwardDiff => Some(1.0),
        _ => None,
    };
    if let Some(a) = alpha {
        if !(0.0..=1.0).contains(&a) {
            return Err(value_error(
                "Alpha parameter must be within the interval [0,1] for the gbt method",
            ));
        }
        let eye = |scale: f64| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| (0..n).map(|j| if i == j { scale } else { 0.0 }).collect())
                .collect()
        };
        let ima: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| eye(1.0)[i][j] - a * dt * s.a[i][j])
                    .collect()
            })
            .collect();
        let rhs: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| eye(1.0)[i][j] + (1.0 - a) * dt * s.a[i][j])
                    .collect()
            })
            .collect();
        let ad = unnd(&crate::linalg::solve(
            &nd(&ima)?,
            &nd(&rhs)?,
            crate::linalg::AssumeA::General,
            false,
            false,
        )?);
        let bcol: Vec<Vec<f64>> = s.b.iter().map(|v| vec![dt * v]).collect();
        let bd = unnd(&crate::linalg::solve(
            &nd(&ima)?,
            &nd(&bcol)?,
            crate::linalg::AssumeA::General,
            false,
            false,
        )?);
        let ima_t: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| ima[j][i]).collect())
            .collect();
        let ccol: Vec<Vec<f64>> = s.c.iter().map(|v| vec![*v]).collect();
        let cd = unnd(&crate::linalg::solve(
            &nd(&ima_t)?,
            &nd(&ccol)?,
            crate::linalg::AssumeA::General,
            false,
            false,
        )?);
        let bdv: Vec<f64> = bd.iter().map(|r| r[0]).collect();
        let dd = s.d + a * s.c.iter().zip(&bdv).map(|(x, y)| x * y).sum::<f64>();
        return Ok(StateSpace {
            a: ad,
            b: bdv,
            c: cd.iter().map(|r| r[0]).collect(),
            d: dd,
        });
    }
    match method {
        DiscreteMethod::Zoh => {
            let mut em = vec![vec![0.0; n + 1]; n + 1];
            for i in 0..n {
                for j in 0..n {
                    em[i][j] = dt * s.a[i][j];
                }
                em[i][n] = dt * s.b[i];
            }
            let ms = unnd(&crate::linalg::expm(&nd(&em)?)?);
            Ok(StateSpace {
                a: (0..n).map(|i| ms[i][..n].to_vec()).collect(),
                b: (0..n).map(|i| ms[i][n]).collect(),
                c: s.c.clone(),
                d: s.d,
            })
        }
        DiscreteMethod::Foh => {
            let mut em = vec![vec![0.0; n + 2]; n + 2];
            for i in 0..n {
                for j in 0..n {
                    em[i][j] = s.a[i][j] * dt;
                }
                em[i][n] = s.b[i] * dt;
            }
            em[n][n + 1] = 1.0;
            let ms = unnd(&crate::linalg::expm(&nd(&em)?)?);
            let ms11: Vec<Vec<f64>> = (0..n).map(|i| ms[i][..n].to_vec()).collect();
            let ms12: Vec<f64> = (0..n).map(|i| ms[i][n]).collect();
            let ms13: Vec<f64> = (0..n).map(|i| ms[i][n + 1]).collect();
            let prod: Vec<f64> = (0..n)
                .map(|i| ms11[i].iter().zip(&ms13).map(|(x, y)| x * y).sum())
                .collect();
            let bd = (0..n).map(|i| ms12[i] - ms13[i] + prod[i]).collect();
            let dd = s.d + s.c.iter().zip(&ms13).map(|(x, y)| x * y).sum::<f64>();
            Ok(StateSpace {
                a: ms11,
                b: bd,
                c: s.c.clone(),
                d: dd,
            })
        }
        DiscreteMethod::Impulse => {
            if s.d.abs() > 1e-8 {
                return Err(value_error(
                    "Impulse method is only applicable to strictly proper systems",
                ));
            }
            let scaled: Vec<Vec<f64>> =
                s.a.iter()
                    .map(|r| r.iter().map(|v| v * dt).collect())
                    .collect();
            let ad = unnd(&crate::linalg::expm(&nd(&scaled)?)?);
            let bd: Vec<f64> = (0..n)
                .map(|i| ad[i].iter().zip(&s.b).map(|(x, y)| x * y).sum::<f64>() * dt)
                .collect();
            let dd = s.c.iter().zip(&s.b).map(|(x, y)| x * y).sum::<f64>() * dt;
            Ok(StateSpace {
                a: ad,
                b: bd,
                c: s.c.clone(),
                d: dd,
            })
        }
        _ => Err(value_error("unreachable method")),
    }
}

/// `scipy.signal.cont2discrete((num, den), dt, method)`: the discrete transfer function.
///
/// # Errors
/// As [`cont2discrete`], [`tf2ss`] and [`ss2tf`].
pub fn cont2discrete_tf(
    num: &[f64],
    den: &[f64],
    dt: f64,
    method: DiscreteMethod,
) -> Result<(Vec<f64>, Vec<f64>)> {
    ss2tf(&cont2discrete(&tf2ss(num, den)?, dt, method)?)
}

/// `scipy.signal.cont2discrete((z, p, k), dt, method)`: the discrete zeros, poles and gain.
///
/// # Errors
/// As [`cont2discrete`], [`zpk2ss`] and [`ss2zpk`].
pub fn cont2discrete_zpk(f: &Zpk, dt: f64, method: DiscreteMethod) -> Result<Zpk> {
    ss2zpk(&cont2discrete(&zpk2ss(f)?, dt, method)?)
}

// ---------------------------------------------------------------------------------------------------------------------
// frequency responses

/// `scipy.signal.freqresp((num, den), w)`: the response of a continuous system at the angular frequencies `w`, as `(re, im)`.
#[must_use]
pub fn freqresp(num: &[f64], den: &[f64], w: &[f64]) -> Vec<(f64, f64)> {
    super::design::freqs(num, den, w)
}

/// numpy's `unwrap` of a phase in radians.
fn unwrap(phase: &[f64]) -> Vec<f64> {
    let mut out = phase.to_vec();
    let mut offset = 0.0;
    for i in 1..phase.len() {
        let d = phase[i] - phase[i - 1];
        let mut dd = (d + PI).rem_euclid(2.0 * PI) - PI;
        if dd == -PI && d > 0.0 {
            dd = PI;
        }
        let correction = dd - d;
        offset += if d.abs() < PI { 0.0 } else { correction };
        out[i] = phase[i] + offset;
    }
    out
}

fn mag_phase(h: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>) {
    let mag = h.iter().map(|z| 20.0 * z.0.hypot(z.1).log10()).collect();
    let phase: Vec<f64> = h.iter().map(|z| z.1.atan2(z.0)).collect();
    (mag, unwrap(&phase).iter().map(|p| p * 180.0 / PI).collect())
}

/// `scipy.signal.bode((num, den), w)`: the magnitude in decibels and the unwrapped phase in degrees at the frequencies `w`.
#[must_use]
pub fn bode(num: &[f64], den: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    mag_phase(&freqresp(num, den, w))
}

/// `scipy.signal.dfreqresp((num, den, dt), w)`: the response of a discrete system at `w` radians per sample, as `(re, im)`; the
/// polynomials are in positive powers of `z`.
#[must_use]
pub fn dfreqresp(num: &[f64], den: &[f64], w: &[f64]) -> Vec<(f64, f64)> {
    // polynomials in z (not z^-1), evaluated at z = exp(i w)
    let eval = |p: &[f64], z: C| p.iter().fold(c(0.0, 0.0), |acc, co| acc * z + c(*co, 0.0));
    w.iter()
        .map(|&wi| {
            let z = c(wi.cos(), wi.sin());
            let h = eval(num, z) / eval(den, z);
            (h.re, h.im)
        })
        .collect()
}

/// `scipy.signal.dbode((num, den, dt), w)`: the frequencies in radians per second (`w / dt`), the magnitude in decibels and the
/// unwrapped phase in degrees.
#[must_use]
pub fn dbode(num: &[f64], den: &[f64], dt: f64, w: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mag, phase) = mag_phase(&dfreqresp(num, den, w));
    (w.iter().map(|x| x / dt).collect(), mag, phase)
}

// ---------------------------------------------------------------------------------------------------------------------
// simulation of single-input single-output systems

fn matvec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|r| r.iter().zip(x).map(|(p, q)| p * q).sum())
        .collect()
}

fn dotv(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| p * q).sum()
}

/// `linspace(0, stop, n)`.
fn linspace(stop: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![0.0];
    }
    let step = stop / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    v[n - 1] = stop;
    v
}

/// `scipy.signal._default_response_times(A, n)`: `n` times up to seven time constants of the slowest mode.
fn default_response_times(a: &[Vec<f64>], n: usize) -> Result<Vec<f64>> {
    let vals = if a.is_empty() {
        Vec::new()
    } else {
        crate::linalg::eigvals(&nd(a)?)?.to_vec()
    };
    let mut r = vals
        .iter()
        .map(|z| z.re.abs())
        .fold(f64::INFINITY, f64::min);
    if !r.is_finite() || r == 0.0 {
        r = 1.0;
    }
    Ok(linspace(7.0 / r, n))
}

fn expm_vec(m: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    Ok(unnd(&crate::linalg::expm(&nd(m)?)?))
}

/// The response of [`lsim`]: the times, the output and the states (one row per time).
pub type Simulation = (Vec<f64>, Vec<f64>, Vec<Vec<f64>>);

/// `scipy.signal.lsim(system, U, T, X0, interp)` for one input and one output; `u = None` is no input.
///
/// # Errors
/// `ValueError` for a negative first time, unequal steps or an input of the wrong length.
pub fn lsim(
    sys: &StateSpace,
    u: Option<&[f64]>,
    t: &[f64],
    x0: Option<&[f64]>,
    interp: bool,
) -> Result<Simulation> {
    let n = sys.a.len();
    if t.is_empty() {
        return Err(value_error("T must not be empty"));
    }
    let steps = t.len();
    let mut xout: Vec<Vec<f64>> = vec![vec![0.0; n]; steps];
    let x_init = x0.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    if t[0] == 0.0 {
        xout[0] = x_init;
    } else if t[0] > 0.0 {
        let scaled: Vec<Vec<f64>> = sys
            .a
            .iter()
            .map(|r| r.iter().map(|v| v * t[0]).collect())
            .collect();
        xout[0] = matvec(&expm_vec(&scaled)?, &x_init);
    } else {
        return Err(value_error("Initial time must be nonnegative"));
    }
    let no_input = u.is_none_or(|u| u.iter().all(|v| *v == 0.0));
    let out_of = |x: &[f64]| dotv(&sys.c, x);
    if steps == 1 {
        let mut y = out_of(&xout[0]);
        if let (false, Some(u)) = (no_input, u) {
            y += sys.d * u[0];
        }
        return Ok((t.to_vec(), vec![y], xout));
    }
    let dt = t[1] - t[0];
    if t.windows(2)
        .any(|w| ((w[1] - w[0]) - dt).abs() > 1e-8 + 1e-5 * dt.abs())
    {
        return Err(value_error("Time steps are not equally spaced."));
    }
    if no_input {
        let scaled: Vec<Vec<f64>> = sys
            .a
            .iter()
            .map(|r| r.iter().map(|v| v * dt).collect())
            .collect();
        let ad = expm_vec(&scaled)?;
        for i in 1..steps {
            xout[i] = matvec(&ad, &xout[i - 1]);
        }
        let y = xout.iter().map(|x| out_of(x)).collect();
        return Ok((t.to_vec(), y, xout));
    }
    let u = u.unwrap_or(&[]);
    if u.len() != steps {
        return Err(value_error(
            "U must have the same number of rows as elements in T.",
        ));
    }
    if interp {
        // [[A dt, B dt, 0], [0, 0, 1], [0, 0, 0]]
        let mut m = vec![vec![0.0; n + 2]; n + 2];
        for i in 0..n {
            for j in 0..n {
                m[i][j] = sys.a[i][j] * dt;
            }
            m[i][n] = sys.b[i] * dt;
        }
        m[n][n + 1] = 1.0;
        let e = expm_vec(&m)?;
        for i in 1..steps {
            for r in 0..n {
                let bd1 = e[r][n + 1];
                let bd0 = e[r][n] - bd1;
                let ax: f64 = (0..n).map(|j| e[r][j] * xout[i - 1][j]).sum();
                xout[i][r] = ax + bd0 * u[i - 1] + bd1 * u[i];
            }
        }
    } else {
        let mut m = vec![vec![0.0; n + 1]; n + 1];
        for i in 0..n {
            for j in 0..n {
                m[i][j] = sys.a[i][j] * dt;
            }
            m[i][n] = sys.b[i] * dt;
        }
        let e = expm_vec(&m)?;
        for i in 1..steps {
            for r in 0..n {
                let ax: f64 = (0..n).map(|j| e[r][j] * xout[i - 1][j]).sum();
                xout[i][r] = ax + e[r][n] * u[i - 1];
            }
        }
    }
    let y = xout
        .iter()
        .zip(u)
        .map(|(x, ui)| out_of(x) + sys.d * ui)
        .collect();
    Ok((t.to_vec(), y, xout))
}

/// `scipy.signal.step(system, X0, T, N)` for one input and one output: the times and the response to a unit step. `t = None`
/// takes `n` (100 by default) times from the system's time constants.
///
/// # Errors
/// As [`lsim`].
pub fn step(
    sys: &StateSpace,
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let t = match t {
        Some(t) => t.to_vec(),
        None => default_response_times(&sys.a, n.unwrap_or(100))?,
    };
    let u = vec![1.0; t.len()];
    let (tt, y, _) = lsim(sys, Some(&u), &t, x0, false)?;
    Ok((tt, y))
}

/// `scipy.signal.impulse(system, X0, T, N)` for one input and one output: the times and the impulse response.
///
/// # Errors
/// As [`lsim`].
pub fn impulse(
    sys: &StateSpace,
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let x: Vec<f64> = match x0 {
        Some(x0) => sys.b.iter().zip(x0).map(|(b, x)| b + x).collect(),
        None => sys.b.clone(),
    };
    let t = match t {
        Some(t) => t.to_vec(),
        None => default_response_times(&sys.a, n.unwrap_or(100))?,
    };
    let (tt, h, _) = lsim(sys, None, &t, Some(&x), false)?;
    Ok((tt, h))
}

/// `scipy.signal.step((num, den), ...)`.
///
/// # Errors
/// As [`step`] and [`tf2ss`].
pub fn step_tf(
    num: &[f64],
    den: &[f64],
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    step(&tf2ss(num, den)?, x0, t, n)
}

/// `scipy.signal.impulse((num, den), ...)`.
///
/// # Errors
/// As [`impulse`] and [`tf2ss`].
pub fn impulse_tf(
    num: &[f64],
    den: &[f64],
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    impulse(&tf2ss(num, den)?, x0, t, n)
}

/// `scipy.signal.lsim((num, den), ...)`.
///
/// # Errors
/// As [`lsim`] and [`tf2ss`].
pub fn lsim_tf(
    num: &[f64],
    den: &[f64],
    u: Option<&[f64]>,
    t: &[f64],
    x0: Option<&[f64]>,
    interp: bool,
) -> Result<Simulation> {
    lsim(&tf2ss(num, den)?, u, t, x0, interp)
}

/// `scipy.signal.dlsim((A, B, C, D, dt), u, t, x0)` for one input and one output: the times, the output and the states.
///
/// # Errors
/// `ValueError` for a non-positive `dt`, an empty input, or `t` that does not span a sample.
pub fn dlsim(
    sys: &StateSpace,
    dt: f64,
    u: &[f64],
    t: Option<&[f64]>,
    x0: Option<&[f64]>,
) -> Result<Simulation> {
    if dt <= 0.0 || u.is_empty() {
        return Err(value_error("dt must be positive and u non-empty"));
    }
    let n = sys.a.len();
    let (out_samples, stoptime) = match t {
        None => (u.len(), (u.len() - 1) as f64 * dt),
        Some(t) => {
            let stop = *t.last().ok_or_else(|| value_error("t must not be empty"))?;
            ((stop / dt).floor() as usize + 1, stop)
        }
    };
    let tout = linspace(stoptime, out_samples);
    let u_dt: Vec<f64> = match t {
        None => u.to_vec(),
        Some(t) => tout
            .iter()
            .map(|&x| {
                // linear interpolation (and extrapolation) of the input
                let k = t.partition_point(|v| *v <= x).clamp(1, t.len() - 1);
                let (x0_, x1_) = (t[k - 1], t[k]);
                u[k - 1] + (u[k] - u[k - 1]) * (x - x0_) / (x1_ - x0_)
            })
            .collect(),
    };
    let mut xout = vec![vec![0.0; n]; out_samples];
    if let Some(x0) = x0 {
        xout[0] = x0.to_vec();
    }
    let mut yout = vec![0.0; out_samples];
    for i in 0..out_samples - 1 {
        let ax = matvec(&sys.a, &xout[i]);
        xout[i + 1] = ax
            .iter()
            .zip(&sys.b)
            .map(|(a, b)| a + b * u_dt[i])
            .collect();
        yout[i] = dotv(&sys.c, &xout[i]) + sys.d * u_dt[i];
    }
    yout[out_samples - 1] = dotv(&sys.c, &xout[out_samples - 1]) + sys.d * u_dt[out_samples - 1];
    Ok((tout, yout, xout))
}

fn discrete_grid(dt: f64, t: Option<&[f64]>, n: Option<usize>) -> Vec<f64> {
    match t {
        Some(t) => t.to_vec(),
        None => {
            let n = n.unwrap_or(100);
            (0..n)
                .map(|i| i as f64 * (n as f64 * dt) / n as f64)
                .collect()
        }
    }
}

/// `scipy.signal.dstep((A, B, C, D, dt), x0, t, n)` for one input and one output.
///
/// # Errors
/// As [`dlsim`].
pub fn dstep(
    sys: &StateSpace,
    dt: f64,
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let grid = discrete_grid(dt, t, n);
    let u = vec![1.0; grid.len()];
    let (tout, y, _) = dlsim(sys, dt, &u, Some(&grid), x0)?;
    Ok((tout, y))
}

/// `scipy.signal.dimpulse((A, B, C, D, dt), x0, t, n)` for one input and one output.
///
/// # Errors
/// As [`dlsim`].
pub fn dimpulse(
    sys: &StateSpace,
    dt: f64,
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let grid = discrete_grid(dt, t, n);
    let mut u = vec![0.0; grid.len()];
    u[0] = 1.0;
    let (tout, y, _) = dlsim(sys, dt, &u, Some(&grid), x0)?;
    Ok((tout, y))
}

/// `scipy.signal.dstep((num, den, dt), ...)`.
///
/// # Errors
/// As [`dstep`] and [`tf2ss`].
pub fn dstep_tf(
    num: &[f64],
    den: &[f64],
    dt: f64,
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    dstep(&tf2ss(num, den)?, dt, x0, t, n)
}

/// `scipy.signal.dimpulse((num, den, dt), ...)`.
///
/// # Errors
/// As [`dimpulse`] and [`tf2ss`].
pub fn dimpulse_tf(
    num: &[f64],
    den: &[f64],
    dt: f64,
    x0: Option<&[f64]>,
    t: Option<&[f64]>,
    n: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    dimpulse(&tf2ss(num, den)?, dt, x0, t, n)
}

/// `scipy.signal.dlsim((num, den, dt), u, t, x0)`.
///
/// # Errors
/// As [`dlsim`] and [`tf2ss`].
pub fn dlsim_tf(
    num: &[f64],
    den: &[f64],
    dt: f64,
    u: &[f64],
    t: Option<&[f64]>,
    x0: Option<&[f64]>,
) -> Result<Simulation> {
    dlsim(&tf2ss(num, den)?, dt, u, t, x0)
}
