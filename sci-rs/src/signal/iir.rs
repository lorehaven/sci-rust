//! IIR filter design: `butter`, `cheby1`, `cheby2`, `iirfilter`, the zero-pole-gain transforms (`lp2lp_zpk`, `lp2hp_zpk`,
//! `lp2bp_zpk`, `lp2bs_zpk`, `bilinear_zpk`), and the conversions `zpk2tf`, `tf2zpk`, `zpk2sos`, `tf2sos`, `sos2zpk`.

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::ndarray::NdArray;

use super::filter::Sos;
use crate::{ErrorKind, NumError, Result};

type C = Complex<f64>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn c(re: f64, im: f64) -> C {
    Complex { re, im }
}

fn csinh(z: C) -> C {
    c(z.re.sinh() * z.im.cos(), z.re.cosh() * z.im.sin())
}

fn prod(v: &[C]) -> C {
    v.iter().fold(c(1.0, 0.0), |acc, &x| acc * x)
}

/// Zeros, poles and gain.
#[derive(Clone, Debug, PartialEq)]
pub struct Zpk {
    /// The zeros.
    pub z: Vec<C>,
    /// The poles.
    pub p: Vec<C>,
    /// The gain.
    pub k: f64,
}

/// The kind of filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandType {
    /// Low-pass.
    Lowpass,
    /// High-pass.
    Highpass,
    /// Band-pass.
    Bandpass,
    /// Band-stop.
    Bandstop,
}

/// The analog prototype of [`iirfilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FilterType {
    /// Butterworth.
    Butter,
    /// Chebyshev type I with the pass-band ripple in dB.
    Cheby1(f64),
    /// Chebyshev type II with the stop-band attenuation in dB.
    Cheby2(f64),
    /// Elliptic (Cauer) with the pass-band ripple and the stop-band attenuation in dB.
    Ellip(f64, f64),
    /// Bessel with a normalisation.
    Bessel(BesselNorm),
}

/// The frequency normalisation of a Bessel filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BesselNorm {
    /// The phase response reaches its midpoint at 1 rad/s (the default).
    #[default]
    Phase,
    /// The group delay in the pass band is 1.
    Delay,
    /// The gain is -3 dB at 1 rad/s.
    Mag,
}

/// `scipy.signal.buttap(N)`: the analog Butterworth prototype.
#[must_use]
pub fn buttap(n: usize) -> Zpk {
    let nf = n as f64;
    let p = (0..n)
        .map(|i| {
            let m = -nf + 1.0 + 2.0 * i as f64;
            let e = Complex::exp(c(0.0, PI * m / (2.0 * nf)));
            -e
        })
        .collect();
    Zpk {
        z: Vec::new(),
        p,
        k: 1.0,
    }
}

/// `scipy.signal.cheb1ap(N, rp)`.
#[must_use]
pub fn cheb1ap(n: usize, rp: f64) -> Zpk {
    if n == 0 {
        return Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 10f64.powf(-rp / 20.0),
        };
    }
    let nf = n as f64;
    let eps = (10f64.powf(0.1 * rp) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / nf;
    let p: Vec<C> = (0..n)
        .map(|i| {
            let m = -nf + 1.0 + 2.0 * i as f64;
            let theta = PI * m / (2.0 * nf);
            -csinh(c(mu, theta))
        })
        .collect();
    let neg: Vec<C> = p.iter().map(|&x| -x).collect();
    let mut k = prod(&neg).re;
    if n.is_multiple_of(2) {
        k /= (1.0 + eps * eps).sqrt();
    }
    Zpk {
        z: Vec::new(),
        p,
        k,
    }
}

/// `scipy.signal.cheb2ap(N, rs)`.
#[must_use]
pub fn cheb2ap(n: usize, rs: f64) -> Zpk {
    if n == 0 {
        return Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 1.0,
        };
    }
    let nf = n as f64;
    let de = 1.0 / (10f64.powf(0.1 * rs) - 1.0).sqrt();
    let mu = (1.0 / de).asinh() / nf;
    let m: Vec<f64> = if !n.is_multiple_of(2) {
        let mut v: Vec<f64> = Vec::new();
        let mut x = -nf + 1.0;
        while x < 0.0 {
            v.push(x);
            x += 2.0;
        }
        let mut x = 2.0;
        while x < nf {
            v.push(x);
            x += 2.0;
        }
        v
    } else {
        (0..n).map(|i| -nf + 1.0 + 2.0 * i as f64).collect()
    };
    let z: Vec<C> = m
        .iter()
        .map(|&mv| c(0.0, 1.0) / c((mv * PI / (2.0 * nf)).sin(), 0.0))
        .collect();
    let p: Vec<C> = (0..n)
        .map(|i| {
            let m1 = -nf + 1.0 + 2.0 * i as f64;
            let theta1 = PI * m1 / (2.0 * nf);
            c(-1.0, 0.0) / csinh(c(mu, theta1))
        })
        .collect();
    let nump: Vec<C> = p.iter().map(|&x| -x).collect();
    let numz: Vec<C> = z.iter().map(|&x| -x).collect();
    let k = (prod(&nump) / prod(&numz)).re;
    Zpk { z, p, k }
}

fn relative_degree(z: &[C], p: &[C]) -> Result<usize> {
    p.len().checked_sub(z.len()).ok_or_else(|| {
        value_error("Improper transfer function. `Z` must have fewer elements than `P`.")
    })
}

/// `scipy.signal.lp2lp_zpk(z, p, k, wo)`.
///
/// # Errors
/// `ValueError` for an improper transfer function.
pub fn lp2lp_zpk(f: &Zpk, wo: f64) -> Result<Zpk> {
    let degree = relative_degree(&f.z, &f.p)?;
    Ok(Zpk {
        z: f.z.iter().map(|&z| z * wo).collect(),
        p: f.p.iter().map(|&p| p * wo).collect(),
        k: f.k * wo.powi(degree as i32),
    })
}

/// `scipy.signal.lp2hp_zpk(z, p, k, wo)`.
///
/// # Errors
/// `ValueError` for an improper transfer function.
pub fn lp2hp_zpk(f: &Zpk, wo: f64) -> Result<Zpk> {
    let degree = relative_degree(&f.z, &f.p)?;
    let mut z: Vec<C> = f.z.iter().map(|&z| c(wo, 0.0) / z).collect();
    let p: Vec<C> = f.p.iter().map(|&p| c(wo, 0.0) / p).collect();
    z.extend(std::iter::repeat_n(c(0.0, 0.0), degree));
    let nz: Vec<C> = f.z.iter().map(|&x| -x).collect();
    let np: Vec<C> = f.p.iter().map(|&x| -x).collect();
    let k = f.k * (prod(&nz) / prod(&np)).re;
    Ok(Zpk { z, p, k })
}

/// `scipy.signal.lp2bp_zpk(z, p, k, wo, bw)`.
///
/// # Errors
/// `ValueError` for an improper transfer function.
pub fn lp2bp_zpk(f: &Zpk, wo: f64, bw: f64) -> Result<Zpk> {
    let degree = relative_degree(&f.z, &f.p)?;
    let zl: Vec<C> = f.z.iter().map(|&z| z * (bw / 2.0)).collect();
    let pl: Vec<C> = f.p.iter().map(|&p| p * (bw / 2.0)).collect();
    let split = |v: &[C]| -> Vec<C> {
        let root = |x: C| (x * x - c(wo * wo, 0.0)).sqrt();
        let mut out: Vec<C> = v.iter().map(|&x| x + root(x)).collect();
        out.extend(v.iter().map(|&x| x - root(x)));
        out
    };
    let mut z = split(&zl);
    let p = split(&pl);
    z.extend(std::iter::repeat_n(c(0.0, 0.0), degree));
    Ok(Zpk {
        z,
        p,
        k: f.k * bw.powi(degree as i32),
    })
}

/// `scipy.signal.lp2bs_zpk(z, p, k, wo, bw)`.
///
/// # Errors
/// `ValueError` for an improper transfer function.
pub fn lp2bs_zpk(f: &Zpk, wo: f64, bw: f64) -> Result<Zpk> {
    let degree = relative_degree(&f.z, &f.p)?;
    let zh: Vec<C> = f.z.iter().map(|&z| c(bw / 2.0, 0.0) / z).collect();
    let ph: Vec<C> = f.p.iter().map(|&p| c(bw / 2.0, 0.0) / p).collect();
    let split = |v: &[C]| -> Vec<C> {
        let root = |x: C| (x * x - c(wo * wo, 0.0)).sqrt();
        let mut out: Vec<C> = v.iter().map(|&x| x + root(x)).collect();
        out.extend(v.iter().map(|&x| x - root(x)));
        out
    };
    let mut z = split(&zh);
    let p = split(&ph);
    z.extend(std::iter::repeat_n(c(0.0, wo), degree));
    z.extend(std::iter::repeat_n(c(0.0, -wo), degree));
    let nz: Vec<C> = f.z.iter().map(|&x| -x).collect();
    let np: Vec<C> = f.p.iter().map(|&x| -x).collect();
    let k = f.k * (prod(&nz) / prod(&np)).re;
    Ok(Zpk { z, p, k })
}

/// `scipy.signal.bilinear_zpk(z, p, k, fs)`.
///
/// # Errors
/// `ValueError` for an improper transfer function.
pub fn bilinear_zpk(f: &Zpk, fs: f64) -> Result<Zpk> {
    let degree = relative_degree(&f.z, &f.p)?;
    let fs2 = 2.0 * fs;
    let z: Vec<C> =
        f.z.iter()
            .map(|&z| (c(fs2, 0.0) + z) / (c(fs2, 0.0) - z))
            .collect();
    let p: Vec<C> =
        f.p.iter()
            .map(|&p| (c(fs2, 0.0) + p) / (c(fs2, 0.0) - p))
            .collect();
    let mut zz = z;
    zz.extend(std::iter::repeat_n(c(-1.0, 0.0), degree));
    let nz: Vec<C> = f.z.iter().map(|&x| c(fs2, 0.0) - x).collect();
    let np: Vec<C> = f.p.iter().map(|&x| c(fs2, 0.0) - x).collect();
    let k = f.k * (prod(&nz) / prod(&np)).re;
    Ok(Zpk { z: zz, p, k })
}

/// The polynomial with the given roots, highest degree first (`numpy.poly`), real if the roots come in conjugate pairs.
fn poly(roots: &[C]) -> Vec<f64> {
    let mut a = vec![c(1.0, 0.0)];
    for &r in roots {
        let mut next = vec![c(0.0, 0.0); a.len() + 1];
        for (i, &ai) in a.iter().enumerate() {
            next[i] += ai;
            next[i + 1] -= ai * r;
        }
        a = next;
    }
    a.iter().map(|x| x.re).collect()
}

/// `scipy.signal.zpk2tf(z, p, k)`.
#[must_use]
pub fn zpk2tf(f: &Zpk) -> (Vec<f64>, Vec<f64>) {
    let b: Vec<f64> = poly(&f.z).iter().map(|v| v * f.k).collect();
    (b, poly(&f.p))
}

/// The roots of a polynomial given highest degree first (`numpy.roots`).
pub(super) fn roots(coeffs: &[f64]) -> Result<Vec<C>> {
    let mut v: Vec<f64> = coeffs.to_vec();
    while v.len() > 1 && v[0] == 0.0 {
        v.remove(0);
    }
    let mut trailing = 0;
    while v.len() > 1 && v[v.len() - 1] == 0.0 {
        v.pop();
        trailing += 1;
    }
    let n = v.len() - 1;
    let mut out = Vec::new();
    if n >= 1 {
        let mut comp = vec![0.0; n * n];
        for j in 0..n {
            comp[j] = -v[j + 1] / v[0];
        }
        for i in 1..n {
            comp[i * n + i - 1] = 1.0;
        }
        let ev = crate::linalg::eigvals(&NdArray::from_vec(comp, &[n, n])?)?;
        out.extend(ev.to_vec());
    }
    out.extend(std::iter::repeat_n(c(0.0, 0.0), trailing));
    Ok(out)
}

/// `scipy.signal.tf2zpk(b, a)`.
///
/// # Errors
/// `ValueError` for a zero denominator.
pub fn tf2zpk(b: &[f64], a: &[f64]) -> Result<Zpk> {
    let a_trim: Vec<f64> = a.iter().copied().skip_while(|v| *v == 0.0).collect();
    if a_trim.is_empty() {
        return Err(value_error(
            "Denominator must have at least on nonzero element.",
        ));
    }
    let a0 = a_trim[0];
    let num: Vec<f64> = b.iter().map(|v| v / a0).collect();
    let den: Vec<f64> = a_trim.iter().map(|v| v / a0).collect();
    let num: Vec<f64> = {
        let mut lead = 0;
        for v in &num {
            if v.abs() <= 1e-14 {
                lead += 1;
            } else {
                break;
            }
        }
        if lead == num.len() {
            lead -= 1;
        }
        num[lead..].to_vec()
    };
    let k = num[0];
    let nb: Vec<f64> = num.iter().map(|v| v / k).collect();
    Ok(Zpk {
        z: roots(&nb)?,
        p: roots(&den)?,
        k,
    })
}

fn cplxreal(z: &[C]) -> Result<(Vec<C>, Vec<f64>)> {
    if z.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let tol = 100.0 * f64::EPSILON;
    let mut zs = z.to_vec();
    zs.sort_by(|a, b| {
        a.re.partial_cmp(&b.re)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                a.im.abs()
                    .partial_cmp(&b.im.abs())
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    let is_real = |x: &C| x.im.abs() <= tol * x.norm();
    let zr: Vec<f64> = zs.iter().filter(|x| is_real(x)).map(|x| x.re).collect();
    if zr.len() == zs.len() {
        return Ok((Vec::new(), zr));
    }
    let rest: Vec<C> = zs.iter().copied().filter(|x| !is_real(x)).collect();
    let mut zp: Vec<C> = rest.iter().copied().filter(|x| x.im > 0.0).collect();
    let mut zn: Vec<C> = rest.iter().copied().filter(|x| x.im < 0.0).collect();
    if zp.len() != zn.len() {
        return Err(value_error(
            "Array contains complex value with no matching conjugate.",
        ));
    }
    // sort runs of equal real parts by |imag|
    let mut start = 0;
    while start < zp.len() {
        let mut stop = start + 1;
        while stop < zp.len() && (zp[stop].re - zp[stop - 1].re) <= tol * zp[stop - 1].norm() {
            stop += 1;
        }
        zp[start..stop].sort_by(|a, b| {
            a.im.abs()
                .partial_cmp(&b.im.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        zn[start..stop].sort_by(|a, b| {
            a.im.abs()
                .partial_cmp(&b.im.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        start = stop;
    }
    if zp
        .iter()
        .zip(&zn)
        .any(|(p, n)| (*p - n.conj()).norm() > tol * n.norm())
    {
        return Err(value_error(
            "Array contains complex value with no matching conjugate.",
        ));
    }
    let zc: Vec<C> = zp
        .iter()
        .zip(&zn)
        .map(|(p, n)| (*p + n.conj()) / 2.0)
        .collect();
    Ok((zc, zr))
}

fn is_real(x: C) -> bool {
    x.im == 0.0
}

fn nearest_idx(fro: &[C], to: C, which: &str) -> usize {
    let mut order: Vec<usize> = (0..fro.len()).collect();
    order.sort_by(|&a, &b| {
        (fro[a] - to)
            .norm()
            .partial_cmp(&(fro[b] - to).norm())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    match which {
        "any" => order[0],
        "real" => order
            .iter()
            .copied()
            .find(|&i| is_real(fro[i]))
            .unwrap_or(order[0]),
        _ => order
            .iter()
            .copied()
            .find(|&i| !is_real(fro[i]))
            .unwrap_or(order[0]),
    }
}

fn single_zpksos(z: &[C], p: &[C]) -> Sos {
    let (b, a) = zpk2tf(&Zpk {
        z: z.to_vec(),
        p: p.to_vec(),
        k: 1.0,
    });
    let mut sos = [0.0; 6];
    for (i, v) in b.iter().enumerate() {
        sos[3 - b.len() + i] = *v;
    }
    for (i, v) in a.iter().enumerate() {
        sos[6 - a.len() + i] = *v;
    }
    sos
}

/// How poles and zeros are paired in [`zpk2sos`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    /// Keep the sections as close to the unit circle as possible with the nearest zeros.
    Nearest,
    /// As `Nearest` but the section with the odd pole is first-order.
    KeepOdd,
    /// The fewest possible sections (analog filters).
    Minimal,
}

/// `scipy.signal.zpk2sos(z, p, k, pairing, analog)`.
///
/// # Errors
/// `ValueError` for roots without a conjugate partner or an improper analog filter.
pub fn zpk2sos(f: &Zpk, pairing: Option<Pairing>, analog: bool) -> Result<Vec<Sos>> {
    let pairing = pairing.unwrap_or(if analog {
        Pairing::Minimal
    } else {
        Pairing::Nearest
    });
    if analog && pairing != Pairing::Minimal {
        return Err(value_error(
            "for analog zpk2sos conversion, pairing must be \"minimal\"",
        ));
    }
    let (mut z, mut p) = (f.z.clone(), f.p.clone());
    if z.is_empty() && p.is_empty() {
        return Ok(vec![if analog {
            [0.0, 0.0, f.k, 0.0, 0.0, 1.0]
        } else {
            [f.k, 0.0, 0.0, 1.0, 0.0, 0.0]
        }]);
    }
    let n_sections;
    if pairing == Pairing::Minimal {
        if p.len() < z.len() {
            return Err(value_error(
                "for analog zpk2sos conversion, must have len(p)>=len(z)",
            ));
        }
        n_sections = p.len().div_ceil(2);
    } else {
        let extra_p = z.len().saturating_sub(p.len());
        p.extend(std::iter::repeat_n(c(0.0, 0.0), extra_p));
        let extra_z = p.len().saturating_sub(z.len());
        z.extend(std::iter::repeat_n(c(0.0, 0.0), extra_z));
        n_sections = p.len().max(z.len()).div_ceil(2);
        if !p.len().is_multiple_of(2) && pairing == Pairing::Nearest {
            p.push(c(0.0, 0.0));
            z.push(c(0.0, 0.0));
        }
    }
    let join = |(zc, zr): (Vec<C>, Vec<f64>)| -> Vec<C> {
        let mut v = zc;
        v.extend(zr.into_iter().map(|r| c(r, 0.0)));
        v
    };
    let mut z = join(cplxreal(&z)?);
    let mut p = join(cplxreal(&p)?);
    let idx_worst = |p: &[C]| -> usize {
        let key = |x: &C| {
            if analog {
                x.re.abs()
            } else {
                (1.0 - x.norm()).abs()
            }
        };
        let mut best = 0;
        for i in 1..p.len() {
            if key(&p[i]) < key(&p[best]) {
                best = i;
            }
        }
        best
    };
    let mut sos = vec![[0.0; 6]; n_sections];
    for si in (0..n_sections).rev() {
        let p1_idx = idx_worst(&p);
        let p1 = p.remove(p1_idx);
        let n_real_p = p.iter().filter(|x| is_real(**x)).count();
        if is_real(p1) && n_real_p == 0 {
            if pairing != Pairing::Minimal {
                let zi = nearest_idx(&z, p1, "real");
                let z1 = z.remove(zi);
                sos[si] = single_zpksos(&[z1, c(0.0, 0.0)], &[p1, c(0.0, 0.0)]);
            } else if !z.is_empty() {
                let zi = nearest_idx(&z, p1, "real");
                let z1 = z.remove(zi);
                sos[si] = single_zpksos(&[z1], &[p1]);
            } else {
                sos[si] = single_zpksos(&[], &[p1]);
            }
        } else if p.len() + 1 == z.len()
            && !is_real(p1)
            && n_real_p == 1
            && z.iter().filter(|x| is_real(**x)).count() == 1
        {
            let zi = nearest_idx(&z, p1, "complex");
            let z1 = z.remove(zi);
            sos[si] = single_zpksos(&[z1, z1.conj()], &[p1, p1.conj()]);
        } else {
            let p2 = if is_real(p1) {
                let real_idx: Vec<usize> = (0..p.len()).filter(|&i| is_real(p[i])).collect();
                let reals: Vec<C> = real_idx.iter().map(|&i| p[i]).collect();
                let p2_idx = real_idx[idx_worst(&reals)];
                p.remove(p2_idx)
            } else {
                p1.conj()
            };
            if !z.is_empty() {
                let zi = nearest_idx(&z, p1, "any");
                let z1 = z.remove(zi);
                if !is_real(z1) {
                    sos[si] = single_zpksos(&[z1, z1.conj()], &[p1, p2]);
                } else if !z.is_empty() {
                    let z2i = nearest_idx(&z, p1, "real");
                    let z2 = z.remove(z2i);
                    sos[si] = single_zpksos(&[z1, z2], &[p1, p2]);
                } else {
                    sos[si] = single_zpksos(&[z1], &[p1, p2]);
                }
            } else {
                sos[si] = single_zpksos(&[], &[p1, p2]);
            }
        }
    }
    for v in &mut sos[0][..3] {
        *v *= f.k;
    }
    Ok(sos)
}

/// `scipy.signal.tf2sos(b, a, pairing, analog)`.
///
/// # Errors
/// As [`tf2zpk`] and [`zpk2sos`].
pub fn tf2sos(b: &[f64], a: &[f64], pairing: Option<Pairing>, analog: bool) -> Result<Vec<Sos>> {
    zpk2sos(&tf2zpk(b, a)?, pairing, analog)
}

/// `scipy.signal.sos2zpk(sos)`.
///
/// # Errors
/// As [`tf2zpk`].
pub fn sos2zpk(sos: &[Sos]) -> Result<Zpk> {
    let mut z = vec![c(0.0, 0.0); 2 * sos.len()];
    let mut p = z.clone();
    let mut k = 1.0;
    for (i, s) in sos.iter().enumerate() {
        let f = tf2zpk(&s[..3], &s[3..])?;
        for (j, v) in f.z.iter().enumerate() {
            z[2 * i + j] = *v;
        }
        for (j, v) in f.p.iter().enumerate() {
            p[2 * i + j] = *v;
        }
        k *= f.k;
    }
    Ok(Zpk { z, p, k })
}

/// The critical frequencies of [`iirfilter`]: one for low and high pass, two for band pass and stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wn {
    /// One frequency.
    One(f64),
    /// A band.
    Two(f64, f64),
}

/// `scipy.signal.iirfilter(N, Wn, rp, rs, btype, analog, ftype, output='zpk', fs)`.
///
/// # Errors
/// `ValueError` for frequencies outside `(0, 1)` (digital) or the wrong number for the band type.
pub fn iirfilter_zpk(
    n: usize,
    wn: Wn,
    btype: BandType,
    analog: bool,
    ftype: FilterType,
    fs: Option<f64>,
) -> Result<Zpk> {
    let scale = |w: f64| -> f64 {
        match fs {
            Some(fs) if !analog => 2.0 * w / fs,
            _ => w,
        }
    };
    let wn = match wn {
        Wn::One(w) => Wn::One(scale(w)),
        Wn::Two(a, b) => Wn::Two(scale(a), scale(b)),
    };
    let freqs: Vec<f64> = match wn {
        Wn::One(w) => vec![w],
        Wn::Two(a, b) => vec![a, b],
    };
    if freqs.iter().any(|w| *w <= 0.0) {
        return Err(value_error(
            "filter critical frequencies must be greater than 0",
        ));
    }
    if freqs.len() > 1 && freqs[0] >= freqs[1] {
        return Err(value_error("Wn[0] must be less than Wn[1]"));
    }
    let proto = match ftype {
        FilterType::Butter => buttap(n),
        FilterType::Cheby1(rp) => cheb1ap(n, rp),
        FilterType::Cheby2(rs) => cheb2ap(n, rs),
        FilterType::Ellip(rp, rs) => ellipap(n, rp, rs)?,
        FilterType::Bessel(norm) => besselap(n, norm)?,
    };
    let sample = 2.0;
    let warped: Vec<f64> = if analog {
        freqs
    } else {
        if freqs.iter().any(|w| *w >= 1.0) {
            return Err(value_error(
                "Digital filter critical frequencies must be 0 < Wn < 1",
            ));
        }
        freqs
            .iter()
            .map(|w| 2.0 * sample * (PI * w / sample).tan())
            .collect()
    };
    let mut out = match btype {
        BandType::Lowpass | BandType::Highpass => {
            if warped.len() != 1 {
                return Err(value_error(
                    "Must specify a single critical frequency Wn for lowpass or highpass filter",
                ));
            }
            if btype == BandType::Lowpass {
                lp2lp_zpk(&proto, warped[0])?
            } else {
                lp2hp_zpk(&proto, warped[0])?
            }
        }
        BandType::Bandpass | BandType::Bandstop => {
            if warped.len() != 2 {
                return Err(value_error(
                    "Wn must specify start and stop frequencies for bandpass or bandstop filter",
                ));
            }
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            if btype == BandType::Bandpass {
                lp2bp_zpk(&proto, wo, bw)?
            } else {
                lp2bs_zpk(&proto, wo, bw)?
            }
        }
    };
    if !analog {
        out = bilinear_zpk(&out, sample)?;
    }
    Ok(out)
}

/// `scipy.signal.iirfilter(...)` with `output='ba'`.
///
/// # Errors
/// As [`iirfilter_zpk`].
pub fn iirfilter_ba(
    n: usize,
    wn: Wn,
    btype: BandType,
    analog: bool,
    ftype: FilterType,
    fs: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    Ok(zpk2tf(&iirfilter_zpk(n, wn, btype, analog, ftype, fs)?))
}

/// `scipy.signal.iirfilter(...)` with `output='sos'`.
///
/// # Errors
/// As [`iirfilter_zpk`] and [`zpk2sos`].
pub fn iirfilter_sos(
    n: usize,
    wn: Wn,
    btype: BandType,
    analog: bool,
    ftype: FilterType,
    fs: Option<f64>,
) -> Result<Vec<Sos>> {
    zpk2sos(
        &iirfilter_zpk(n, wn, btype, analog, ftype, fs)?,
        None,
        analog,
    )
}

/// `scipy.signal.butter(N, Wn, btype, analog, output='ba')`.
///
/// # Errors
/// As [`iirfilter_zpk`].
pub fn butter(n: usize, wn: Wn, btype: BandType, analog: bool) -> Result<(Vec<f64>, Vec<f64>)> {
    iirfilter_ba(n, wn, btype, analog, FilterType::Butter, None)
}

/// `scipy.signal.cheby1(N, rp, Wn, btype, analog, output='ba')`.
///
/// # Errors
/// As [`iirfilter_zpk`].
pub fn cheby1(
    n: usize,
    rp: f64,
    wn: Wn,
    btype: BandType,
    analog: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    iirfilter_ba(n, wn, btype, analog, FilterType::Cheby1(rp), None)
}

/// `scipy.signal.cheby2(N, rs, Wn, btype, analog, output='ba')`.
///
/// # Errors
/// As [`iirfilter_zpk`].
pub fn cheby2(
    n: usize,
    rs: f64,
    wn: Wn,
    btype: BandType,
    analog: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    iirfilter_ba(n, wn, btype, analog, FilterType::Cheby2(rs), None)
}

fn pow10m1(x: f64) -> f64 {
    (std::f64::consts::LN_10 * x).exp_m1()
}

/// Solves `n K(m) / K'(m) = K1(m1) / K1'(m1)` for `m` by nomes (Orfanidis, eq. 49).
fn ellipdeg(n: usize, m1: f64) -> f64 {
    let k1 = crate::special::ellipk(m1);
    let k1p = crate::special::ellipkm1(m1);
    let q1 = (-PI * k1p / k1).exp();
    let q = q1.powf(1.0 / n as f64);
    let num: f64 = (0..=7_i32).map(|m| q.powi(m * (m + 1))).sum();
    let den = 1.0 + 2.0 * (1..=8_i32).map(|m| q.powi(m * m)).sum::<f64>();
    16.0 * q * (num / den).powi(4)
}

/// The real inverse Jacobian `sc` with the complementary modulus: `z` in `w = sc(z, 1 - m)`.
fn arc_jac_sc1(w: f64, m: f64) -> Result<f64> {
    let complement = |kx: f64| ((1.0 - kx) * (1.0 + kx)).sqrt();
    let k = m.sqrt();
    if k > 1.0 {
        return Ok(f64::NAN);
    }
    if k == 1.0 {
        return Ok(w.atan());
    }
    let mut ks = vec![k];
    while *ks.last().unwrap_or(&0.0) != 0.0 {
        let k_ = ks[ks.len() - 1];
        let kp = complement(k_);
        ks.push((1.0 - kp) / (1.0 + kp));
        if ks.len() > 11 {
            return Err(value_error("Landen transformation not converging"));
        }
    }
    let big_k = ks[1..].iter().map(|x| 1.0 + x).product::<f64>() * PI / 2.0;
    // w = i y stays imaginary through the Landen steps
    let mut y = w;
    for pair in ks.windows(2) {
        let (kn, knext) = (pair[0], pair[1]);
        y = 2.0 * y / ((1.0 + knext) * (1.0 + (1.0 + (kn * y).powi(2)).sqrt()));
    }
    Ok(big_k * 2.0 / PI * y.asinh())
}

/// `scipy.signal.ellipap(N, rp, rs)`: the analog elliptic prototype.
///
/// # Errors
/// `ValueError` if `rp` and `rs` cannot be met.
pub fn ellipap(n: usize, rp: f64, rs: f64) -> Result<Zpk> {
    use crate::special::{ellipj, ellipk, ellipkm1};
    const EPS: f64 = 2e-16;
    if n == 0 {
        return Ok(Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 10f64.powf(-rp / 20.0),
        });
    }
    if n == 1 {
        let p = -(1.0 / pow10m1(0.1 * rp)).sqrt();
        return Ok(Zpk {
            z: Vec::new(),
            p: vec![c(p, 0.0)],
            k: -p,
        });
    }
    let eps_sq = pow10m1(0.1 * rp);
    let eps = eps_sq.sqrt();
    let ck1_sq = eps_sq / pow10m1(0.1 * rs);
    if ck1_sq == 0.0 {
        return Err(value_error(
            "Cannot design a filter with given rp and rs specifications.",
        ));
    }
    let val0 = ellipk(ck1_sq);
    let _ = ellipkm1(ck1_sq);
    let m = ellipdeg(n, ck1_sq);
    let capk = ellipk(m);
    let nf = n as f64;
    let js: Vec<f64> = (0..n)
        .map(|i| (1 - n % 2) as f64 + 2.0 * i as f64)
        .filter(|&j| j < nf)
        .collect();
    let sn: Vec<(f64, f64, f64)> = js
        .iter()
        .map(|&j| {
            let (s, cc, d, _) = ellipj(j * capk / nf, m);
            (s, cc, d)
        })
        .collect();
    let mut z: Vec<C> = sn
        .iter()
        .filter(|t| t.0.abs() > EPS)
        .map(|t| c(0.0, 1.0 / (m.sqrt() * t.0)))
        .collect();
    let conj_z: Vec<C> = z.iter().map(|v| c(v.re, -v.im)).collect();
    z.extend(conj_z);
    let r = arc_jac_sc1(1.0 / eps, ck1_sq)?;
    let v0 = capk * r / (nf * val0);
    let (sv, cv, dv, _) = ellipj(v0, 1.0 - m);
    let mut p: Vec<C> = sn
        .iter()
        .map(|&(s, cc, d)| {
            let den = 1.0 - (d * sv).powi(2);
            c(-(cc * d * sv * cv) / den, -(s * dv) / den)
        })
        .collect();
    if n % 2 == 1 {
        let scale = p.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let extra: Vec<C> = p
            .iter()
            .filter(|v| v.im.abs() > EPS * scale)
            .map(|v| c(v.re, -v.im))
            .collect();
        p.extend(extra);
    } else {
        let extra: Vec<C> = p.iter().map(|v| c(v.re, -v.im)).collect();
        p.extend(extra);
    }
    let mut k = (prod(&p.iter().map(|&v| -v).collect::<Vec<_>>())
        / prod(&z.iter().map(|&v| -v).collect::<Vec<_>>()))
    .re;
    if n.is_multiple_of(2) {
        k /= (1.0 + eps_sq).sqrt();
    }
    Ok(Zpk { z, p, k })
}

/// `scipy.signal.besselap(N, norm)`: the analog Bessel prototype.
///
/// # Errors
/// `RuntimeError` if the -3 dB point cannot be found (`mag`).
pub fn besselap(n: usize, norm: BesselNorm) -> Result<Zpk> {
    if n == 0 {
        return Ok(Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 1.0,
        });
    }
    // the roots of the reverse Bessel polynomial, highest power first
    let fact = |m: usize| -> f64 { (1..=m).map(|i| i as f64).product() };
    let coeffs: Vec<f64> = (0..=n)
        .map(|i| {
            let k = n - i;
            fact(2 * n - k) / (fact(n - k) * fact(k) * 2f64.powi((n - k) as i32))
        })
        .collect();
    let mut p = roots(&coeffs)?;
    for root in &mut p {
        for _ in 0..8 {
            let (mut f, mut df) = (c(0.0, 0.0), c(0.0, 0.0));
            for &a in &coeffs {
                df = df * *root + f;
                f = f * *root + c(a, 0.0);
            }
            let step = f / df;
            if !step.re.is_finite() {
                break;
            }
            *root -= step;
        }
    }
    let a_last = coeffs[n];
    let mut k = 1.0;
    match norm {
        BesselNorm::Phase => {
            let f = 10f64.powf(-a_last.log10() / n as f64);
            for v in &mut p {
                *v = c(v.re * f, v.im * f);
            }
        }
        BesselNorm::Delay | BesselNorm::Mag => {
            k = a_last;
            if norm == BesselNorm::Mag {
                let g = |w: f64| -> f64 {
                    let d = p.iter().fold(c(1.0, 0.0), |acc, &q| acc * (c(0.0, w) - q));
                    (k / d.norm()).abs() - 1.0 / 2f64.sqrt()
                };
                let nf = crate::optimize::newton(g, 1.5, None, None, None, 1.48e-8, 0.0, 50)?.root;
                for v in &mut p {
                    *v = c(v.re / nf, v.im / nf);
                }
                k = nf.powi(-(n as i32)) * a_last;
            }
        }
    }
    Ok(Zpk {
        z: Vec::new(),
        p,
        k,
    })
}

/// `scipy.signal.ellip(N, rp, rs, Wn, btype, analog, output='ba')`.
///
/// # Errors
/// As [`iirfilter_zpk`].
pub fn ellip(
    n: usize,
    rp: f64,
    rs: f64,
    wn: Wn,
    btype: BandType,
    analog: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    iirfilter_ba(n, wn, btype, analog, FilterType::Ellip(rp, rs), None)
}

/// `scipy.signal.bessel(N, Wn, btype, analog, norm, output='ba')`.
///
/// # Errors
/// As [`iirfilter_zpk`].
pub fn bessel(
    n: usize,
    wn: Wn,
    btype: BandType,
    analog: bool,
    norm: BesselNorm,
) -> Result<(Vec<f64>, Vec<f64>)> {
    iirfilter_ba(n, wn, btype, analog, FilterType::Bessel(norm), None)
}
