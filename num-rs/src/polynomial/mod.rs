//! `numpy.polynomial`: series in the power, Chebyshev, Legendre, Laguerre, Hermite and probabilists' Hermite bases.
//!
//! The functions of each basis are in a module named as NumPy's (`chebyshev::chebadd`, `legendre::legval`, ...); the
//! [`Series`] type is the class (`Polynomial`, `Chebyshev`, ...) with a domain and a window. Coefficients are `f64`, lowest
//! degree first, and the arithmetic follows NumPy's recurrences, so results agree to rounding.

#![allow(clippy::needless_range_loop, clippy::manual_memcpy)]

mod families;
mod series;

pub use families::*;
pub use series::{
    PrintStyle, Series, default_printstyle, format_float, getdomain, mapdomain, mapparms,
    set_default_printstyle, trimcoef,
};

use num_core::Complex;

use crate::error::{ErrorKind, NumError, Result};
use crate::linalg;
use crate::math::RealOrComplex;
use crate::ndarray::NdArray;
use crate::widest::widened;

/// The six bases of `numpy.polynomial`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `numpy.polynomial.Polynomial`: powers of `x`.
    Polynomial,
    /// `numpy.polynomial.Chebyshev`.
    Chebyshev,
    /// `numpy.polynomial.Legendre`.
    Legendre,
    /// `numpy.polynomial.Laguerre`.
    Laguerre,
    /// `numpy.polynomial.Hermite`.
    Hermite,
    /// `numpy.polynomial.HermiteE`.
    HermiteE,
}

/// What `numpy.polynomial.*.fit(..., full=True)` also gives.
#[derive(Clone, Debug)]
pub struct FitStatus {
    /// Sum of squared residuals.
    pub residuals: Vec<f64>,
    /// Rank of the scaled Vandermonde matrix.
    pub rank: usize,
    /// Its singular values.
    pub singular_values: Vec<f64>,
    /// The `rcond` used.
    pub rcond: f64,
}

fn zero_division() -> NumError {
    NumError::new(ErrorKind::ZeroDivision, "")
}

/// `trimseq`: drops trailing zeros, keeping at least one coefficient.
pub(crate) fn trimseq(mut c: Vec<f64>) -> Vec<f64> {
    while c.len() > 1 && c.last().is_some_and(|&v| v == 0.0) {
        c.pop();
    }
    c
}

/// `as_series([c])`: a trimmed copy.
pub(crate) fn series(c: &[f64]) -> Result<Vec<f64>> {
    if c.is_empty() {
        return Err(NumError::value("Coefficient array is empty"));
    }
    Ok(trimseq(c.to_vec()))
}

fn scaled(c: &[f64], f: impl Fn(f64) -> f64) -> Vec<f64> {
    c.iter().map(|&v| f(v)).collect()
}

pub(crate) fn add(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
    let (mut a, mut b) = (series(c1)?, series(c2)?);
    if a.len() > b.len() {
        for (x, y) in a.iter_mut().zip(&b) {
            *x += y;
        }
        Ok(trimseq(a))
    } else {
        for (x, y) in b.iter_mut().zip(&a) {
            *x += y;
        }
        Ok(trimseq(b))
    }
}

pub(crate) fn sub(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
    let (mut a, b) = (series(c1)?, series(c2)?);
    if a.len() > b.len() {
        for (x, y) in a.iter_mut().zip(&b) {
            *x -= y;
        }
        Ok(trimseq(a))
    } else {
        let mut b = scaled(&b, |v| -v);
        for (x, y) in b.iter_mut().zip(&a) {
            *x += y;
        }
        Ok(trimseq(b))
    }
}

fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

// ---- Chebyshev z-series ------------------------------------------------------------------------------------------

fn c_to_z(c: &[f64]) -> Vec<f64> {
    let n = c.len();
    let mut zs = vec![0.0; 2 * n - 1];
    for (i, v) in c.iter().enumerate() {
        zs[n - 1 + i] = v / 2.0;
    }
    let rev: Vec<f64> = zs.iter().rev().copied().collect();
    zs.iter().zip(&rev).map(|(a, b)| a + b).collect()
}

fn z_to_c(zs: &[f64]) -> Vec<f64> {
    let n = zs.len().div_ceil(2);
    let mut c = zs[n - 1..].to_vec();
    for v in c.iter_mut().skip(1) {
        *v *= 2.0;
    }
    c
}

fn z_div(z1: &[f64], z2: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut z1, mut z2) = (z1.to_vec(), z2.to_vec());
    let (lc1, lc2) = (z1.len(), z2.len());
    if lc2 == 1 {
        for v in &mut z1 {
            *v /= z2[0];
        }
        return (z1, vec![0.0]);
    }
    if lc1 < lc2 {
        return (vec![0.0], z1);
    }
    let dlen = lc1 - lc2;
    let scl = z2[0];
    for v in &mut z2 {
        *v /= scl;
    }
    let mut quo = vec![0.0; dlen + 1];
    let (mut i, mut j) = (0_usize, dlen);
    while i < j {
        let r = z1[i];
        quo[i] = z1[i];
        quo[dlen - i] = r;
        for (k, t) in z2.iter().enumerate() {
            z1[i + k] -= r * t;
            z1[j + k] -= r * t;
        }
        i += 1;
        j -= 1;
    }
    let r = z1[i];
    quo[i] = r;
    for (k, t) in z2.iter().enumerate() {
        z1[i + k] -= r * t;
    }
    for v in &mut quo {
        *v /= scl;
    }
    let rem = z1[i + 1..i + lc2 - 1].to_vec();
    (quo, rem)
}

impl Kind {
    /// The default domain of the class.
    #[must_use]
    pub fn domain(self) -> [f64; 2] {
        if self == Self::Laguerre {
            [0.0, 1.0]
        } else {
            [-1.0, 1.0]
        }
    }

    /// The name of the class in NumPy (`Chebyshev`, `HermiteE`, ...).
    #[must_use]
    pub const fn class_name(self) -> &'static str {
        match self {
            Self::Polynomial => "Polynomial",
            Self::Chebyshev => "Chebyshev",
            Self::Legendre => "Legendre",
            Self::Laguerre => "Laguerre",
            Self::Hermite => "Hermite",
            Self::HermiteE => "HermiteE",
        }
    }

    /// The letter of the basis polynomials in the printed forms (`T`, `P`, `L`, `H`, `He`); none for powers.
    #[must_use]
    pub const fn basis_name(self) -> Option<&'static str> {
        match self {
            Self::Polynomial => None,
            Self::Chebyshev => Some("T"),
            Self::Legendre => Some("P"),
            Self::Laguerre => Some("L"),
            Self::Hermite => Some("H"),
            Self::HermiteE => Some("He"),
        }
    }

    /// The default window of the class.
    #[must_use]
    pub fn window(self) -> [f64; 2] {
        self.domain()
    }

    pub(crate) fn line(self, off: f64, scl: f64) -> Vec<f64> {
        if scl == 0.0 {
            return vec![off];
        }
        match self {
            Self::Laguerre => vec![off + scl, -scl],
            Self::Hermite => vec![off, scl / 2.0],
            _ => vec![off, scl],
        }
    }

    pub(crate) fn mulx(self, c: &[f64]) -> Result<Vec<f64>> {
        let c = series(c)?;
        if c.len() == 1 && c[0] == 0.0 {
            return Ok(c);
        }
        let n = c.len();
        let mut p = vec![0.0; n + 1];
        match self {
            Self::Polynomial => p[1..].copy_from_slice(&c),
            Self::Chebyshev => {
                p[1] = c[0];
                if n > 1 {
                    let tmp: Vec<f64> = c[1..].iter().map(|v| v / 2.0).collect();
                    p[2..].copy_from_slice(&tmp);
                    for (a, t) in p.iter_mut().zip(&tmp) {
                        *a += t;
                    }
                }
            }
            Self::Legendre => {
                p[1] = c[0];
                for i in 1..n {
                    let (j, k, s) = (i + 1, i - 1, 2 * i + 1);
                    p[j] = c[i] * j as f64 / s as f64;
                    p[k] += c[i] * i as f64 / s as f64;
                }
            }
            Self::Laguerre => {
                p[0] = c[0];
                p[1] = -c[0];
                for i in 1..n {
                    p[i + 1] = -c[i] * (i + 1) as f64;
                    p[i] += c[i] * (2 * i + 1) as f64;
                    p[i - 1] -= c[i] * i as f64;
                }
            }
            Self::Hermite => {
                p[1] = c[0] / 2.0;
                for i in 1..n {
                    p[i + 1] = c[i] / 2.0;
                    p[i - 1] += c[i] * i as f64;
                }
            }
            Self::HermiteE => {
                p[1] = c[0];
                for i in 1..n {
                    p[i + 1] = c[i];
                    p[i - 1] += c[i] * i as f64;
                }
            }
        }
        Ok(p)
    }

    pub(crate) fn mul(self, c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        let (c1, c2) = (series(c1)?, series(c2)?);
        match self {
            Self::Polynomial => return Ok(trimseq(convolve(&c1, &c2))),
            Self::Chebyshev => {
                return Ok(trimseq(z_to_c(&convolve(&c_to_z(&c1), &c_to_z(&c2)))));
            }
            _ => {}
        }
        let (c, xs) = if c1.len() > c2.len() {
            (c2, c1)
        } else {
            (c1, c2)
        };
        let times = |s: f64| scaled(&xs, |v| v * s);
        let (mut c0, mut c1);
        if c.len() == 1 {
            c0 = times(c[0]);
            c1 = vec![0.0];
        } else if c.len() == 2 {
            c0 = times(c[0]);
            c1 = times(c[1]);
        } else {
            let mut nd = c.len();
            c0 = times(c[c.len() - 2]);
            c1 = times(c[c.len() - 1]);
            for i in 3..=c.len() {
                let tmp = c0;
                nd -= 1;
                let (m, d) = ((nd - 1) as f64, nd as f64);
                let base = times(c[c.len() - i]);
                match self {
                    Self::Legendre => {
                        c0 = sub(&base, &scaled(&c1, |v| v * m / d))?;
                        let mx = self.mulx(&c1)?;
                        c1 = add(&tmp, &scaled(&mx, |v| v * (2 * nd - 1) as f64 / d))?;
                    }
                    Self::Laguerre => {
                        c0 = sub(&base, &scaled(&c1, |v| v * m / d))?;
                        let mx = self.mulx(&c1)?;
                        let inner = sub(&scaled(&c1, |v| (2 * nd - 1) as f64 * v), &mx)?;
                        c1 = add(&tmp, &scaled(&inner, |v| v / d))?;
                    }
                    Self::Hermite => {
                        c0 = sub(&base, &scaled(&c1, |v| v * (2.0 * m)))?;
                        c1 = add(&tmp, &scaled(&self.mulx(&c1)?, |v| v * 2.0))?;
                    }
                    _ => {
                        c0 = sub(&base, &scaled(&c1, |v| v * m))?;
                        c1 = add(&tmp, &self.mulx(&c1)?)?;
                    }
                }
            }
        }
        match self {
            Self::Legendre => add(&c0, &self.mulx(&c1)?),
            Self::Laguerre => {
                let mx = self.mulx(&c1)?;
                add(&c0, &sub(&c1, &mx)?)
            }
            Self::Hermite => add(&c0, &scaled(&self.mulx(&c1)?, |v| v * 2.0)),
            _ => add(&c0, &self.mulx(&c1)?),
        }
    }

    fn generic_div(self, c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let (c1, c2) = (series(c1)?, series(c2)?);
        if c2[c2.len() - 1] == 0.0 {
            return Err(zero_division());
        }
        let (lc1, lc2) = (c1.len(), c2.len());
        if lc1 < lc2 {
            return Ok((vec![0.0], c1));
        }
        if lc2 == 1 {
            let d = c2[0];
            return Ok((scaled(&c1, |v| v / d), vec![0.0]));
        }
        let mut quo = vec![0.0; lc1 - lc2 + 1];
        let mut rem = c1;
        for i in (0..=lc1 - lc2).rev() {
            let mut unit = vec![0.0; i];
            unit.push(1.0);
            let p = self.mul(&unit, &c2)?;
            let q = rem[rem.len() - 1] / p[p.len() - 1];
            rem.pop();
            for (r, x) in rem.iter_mut().zip(&p) {
                *r -= q * x;
            }
            quo[i] = q;
        }
        Ok((quo, trimseq(rem)))
    }

    pub(crate) fn div(self, c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        match self {
            Self::Polynomial => {
                let (mut c1, c2) = (series(c1)?, series(c2)?);
                if c2[c2.len() - 1] == 0.0 {
                    return Err(zero_division());
                }
                let (lc1, lc2) = (c1.len(), c2.len());
                if lc1 < lc2 {
                    return Ok((vec![0.0], c1));
                }
                if lc2 == 1 {
                    let d = c2[0];
                    return Ok((scaled(&c1, |v| v / d), vec![0.0]));
                }
                let dlen = lc1 - lc2;
                let scl = c2[lc2 - 1];
                let c2: Vec<f64> = c2[..lc2 - 1].iter().map(|v| v / scl).collect();
                let (mut i, mut j) = (dlen as isize, lc1 as isize - 1);
                while i >= 0 {
                    let cj = c1[j as usize];
                    for (k, t) in c2.iter().enumerate() {
                        c1[i as usize + k] -= t * cj;
                    }
                    i -= 1;
                    j -= 1;
                }
                let split = (j + 1) as usize;
                let quo = scaled(&c1[split..], |v| v / scl);
                Ok((quo, trimseq(c1[..split].to_vec())))
            }
            Self::Chebyshev => {
                let (c1, c2) = (series(c1)?, series(c2)?);
                if c2[c2.len() - 1] == 0.0 {
                    return Err(zero_division());
                }
                let (lc1, lc2) = (c1.len(), c2.len());
                if lc1 < lc2 {
                    return Ok((vec![0.0], c1));
                }
                if lc2 == 1 {
                    let d = c2[0];
                    return Ok((scaled(&c1, |v| v / d), vec![0.0]));
                }
                let (quo, rem) = z_div(&c_to_z(&c1), &c_to_z(&c2));
                Ok((trimseq(z_to_c(&quo)), trimseq(z_to_c(&rem))))
            }
            _ => self.generic_div(c1, c2),
        }
    }

    pub(crate) fn pow(self, c: &[f64], power: usize, maxpower: Option<usize>) -> Result<Vec<f64>> {
        let c = series(c)?;
        if maxpower.is_some_and(|m| power > m) {
            return Err(NumError::value("Power is too large"));
        }
        match power {
            0 => return Ok(vec![1.0]),
            1 => return Ok(c),
            _ => {}
        }
        match self {
            Self::Polynomial => {
                let mut prd = c.clone();
                for _ in 2..=power {
                    prd = convolve(&prd, &c);
                }
                Ok(prd)
            }
            Self::Chebyshev => {
                let zs = c_to_z(&c);
                let mut prd = zs.clone();
                for _ in 2..=power {
                    prd = convolve(&prd, &zs);
                }
                Ok(z_to_c(&prd))
            }
            _ => {
                let mut prd = c.clone();
                for _ in 2..=power {
                    prd = self.mul(&prd, &c)?;
                }
                Ok(prd)
            }
        }
    }

    pub(crate) fn val(self, x: f64, c: &[f64]) -> f64 {
        let n = c.len();
        if self == Self::Polynomial {
            let mut c0 = c[n - 1] + x * 0.0;
            for i in 2..=n {
                c0 = c[n - i] + c0 * x;
            }
            return c0;
        }
        let (mut c0, mut c1);
        if n == 1 {
            c0 = c[0];
            c1 = 0.0;
        } else if n == 2 {
            c0 = c[0];
            c1 = c[1];
        } else {
            let mut nd = n;
            c0 = c[n - 2];
            c1 = c[n - 1];
            for i in 3..=n {
                let tmp = c0;
                nd -= 1;
                let (m, d) = ((nd - 1) as f64, nd as f64);
                match self {
                    Self::Chebyshev => {
                        c0 = c[n - i] - c1;
                        c1 = tmp + c1 * (2.0 * x);
                    }
                    Self::Legendre => {
                        c0 = c[n - i] - c1 * (m / d);
                        c1 = tmp + c1 * x * ((2 * nd - 1) as f64 / d);
                    }
                    Self::Laguerre => {
                        c0 = c[n - i] - c1 * m / d;
                        c1 = tmp + c1 * ((2 * nd - 1) as f64 - x) / d;
                    }
                    Self::Hermite => {
                        c0 = c[n - i] - c1 * (2.0 * m);
                        c1 = tmp + c1 * (x * 2.0);
                    }
                    _ => {
                        c0 = c[n - i] - c1 * m;
                        c1 = tmp + c1 * x;
                    }
                }
            }
        }
        match self {
            Self::Laguerre => c0 + c1 * (1.0 - x),
            Self::Hermite => c0 + c1 * (x * 2.0),
            _ => c0 + c1 * x,
        }
    }

    /// [`Kind::val`] at every point of `x`, in blocks: the recurrence runs one degree at a time over a whole block (the points
    /// are independent, so those loops vectorise), with the same operations for each point as `val`.
    pub(crate) fn vals(self, x: &[f64], c: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        eval_blocks(self, x, c, &mut out);
        out
    }

    #[inline(always)]
    fn val_block<const L: usize>(self, x: &[f64; L], c: &[f64], out: &mut [f64; L]) {
        let n = c.len();
        if self == Self::Polynomial {
            for (y, &x) in out.iter_mut().zip(x) {
                *y = c[n - 1] + x * 0.0;
            }
            for i in 2..=n {
                for (y, &x) in out.iter_mut().zip(x) {
                    *y = c[n - i] + *y * x;
                }
            }
            return;
        }
        let (mut c0, mut c1) = match n {
            1 => ([c[0]; L], [0.0; L]),
            _ => ([c[n - 2]; L], [c[n - 1]; L]),
        };
        /// One degree of the recurrence over the block: `step(c0, c1, x)` gives the next pair.
        #[inline(always)]
        fn degree<const L: usize>(
            c0: &mut [f64; L],
            c1: &mut [f64; L],
            x: &[f64; L],
            step: impl Fn(f64, f64, f64) -> (f64, f64),
        ) {
            for l in 0..L {
                (c0[l], c1[l]) = step(c0[l], c1[l], x[l]);
            }
        }
        let mut nd = n;
        for i in 3..=n {
            nd -= 1;
            let (m, d) = ((nd - 1) as f64, nd as f64);
            let top = (2 * nd - 1) as f64;
            let next = c[n - i];
            match self {
                Self::Chebyshev => degree(&mut c0, &mut c1, x, |tmp, c1, x| {
                    (next - c1, tmp + c1 * (2.0 * x))
                }),
                Self::Legendre => {
                    let (down, up) = (m / d, top / d);
                    degree(&mut c0, &mut c1, x, |tmp, c1, x| {
                        (next - c1 * down, tmp + c1 * x * up)
                    });
                }
                Self::Laguerre => degree(&mut c0, &mut c1, x, |tmp, c1, x| {
                    (next - c1 * m / d, tmp + c1 * (top - x) / d)
                }),
                Self::Hermite => degree(&mut c0, &mut c1, x, |tmp, c1, x| {
                    (next - c1 * (2.0 * m), tmp + c1 * (x * 2.0))
                }),
                _ => degree(&mut c0, &mut c1, x, |tmp, c1, x| {
                    (next - c1 * m, tmp + c1 * x)
                }),
            }
        }
        for l in 0..L {
            let x = x[l];
            out[l] = c0[l]
                + c1[l]
                    * match self {
                        Self::Laguerre => 1.0 - x,
                        Self::Hermite => x * 2.0,
                        _ => x,
                    };
        }
    }

    pub(crate) fn vander(self, x: &[f64], deg: usize) -> Vec<Vec<f64>> {
        self.vander_flat(x, deg)
            .chunks(deg + 1)
            .map(<[f64]>::to_vec)
            .collect()
    }

    /// [`Kind::vander`] as one row-major array: row `r` holds the basis polynomials of degrees `0..=deg` at `x[r]`. The
    /// recurrence runs on blocks of rows, one degree at a time over the whole block (the rows are independent, so that loop
    /// vectorises), and the block is then written out row by row.
    pub(crate) fn vander_flat(self, x: &[f64], deg: usize) -> Vec<f64> {
        const ROWS: usize = 256;
        let width = deg + 1;
        let mut out = vec![0.0; x.len() * width];
        let mut cols = vec![[0.0_f64; ROWS]; width];
        for (xs, rows) in x.chunks(ROWS).zip(out.chunks_mut(ROWS * width)) {
            let m = xs.len();
            for (c, &x) in cols[0][..m].iter_mut().zip(xs) {
                *c = x * 0.0 + 1.0;
            }
            if deg > 0 {
                for (c, &x) in cols[1][..m].iter_mut().zip(xs) {
                    *c = match self {
                        Self::Laguerre => 1.0 - x,
                        Self::Hermite => x * 2.0,
                        _ => x,
                    };
                }
                for i in 2..=deg {
                    let k = i as f64;
                    let (done, rest) = cols.split_at_mut(i);
                    let (p2, p1) = (&done[i - 2], &done[i - 1]);
                    let cur = &mut rest[0];
                    let terms = cur[..m].iter_mut().zip(&p1[..m]).zip(&p2[..m]).zip(xs);
                    match self {
                        Self::Polynomial => {
                            for (((c, &a), _), &x) in terms {
                                *c = a * x;
                            }
                        }
                        Self::Chebyshev => {
                            for (((c, &a), &b), &x) in terms {
                                *c = a * (2.0 * x) - b;
                            }
                        }
                        Self::Legendre => {
                            for (((c, &a), &b), &x) in terms {
                                *c = (a * x * (2.0 * k - 1.0) - b * (k - 1.0)) / k;
                            }
                        }
                        Self::Laguerre => {
                            for (((c, &a), &b), &x) in terms {
                                *c = (a * (2.0 * k - 1.0 - x) - b * (k - 1.0)) / k;
                            }
                        }
                        Self::Hermite => {
                            for (((c, &a), &b), &x) in terms {
                                *c = a * (x * 2.0) - b * (2.0 * (k - 1.0));
                            }
                        }
                        Self::HermiteE => {
                            for (((c, &a), &b), &x) in terms {
                                *c = a * x - b * (k - 1.0);
                            }
                        }
                    }
                }
            }
            for (r, row) in rows.chunks_mut(width).enumerate() {
                for (slot, col) in row.iter_mut().zip(&cols) {
                    *slot = col[r];
                }
            }
        }
        out
    }

    pub(crate) fn der(self, c: &[f64], m: usize, scl: f64) -> Vec<f64> {
        let mut c = c.to_vec();
        if m == 0 {
            return c;
        }
        let mut n = c.len();
        if m >= n {
            return vec![0.0];
        }
        for _ in 0..m {
            n -= 1;
            for v in &mut c {
                *v *= scl;
            }
            let mut der = vec![0.0; n];
            match self {
                Self::Polynomial | Self::HermiteE => {
                    for j in (1..=n).rev() {
                        der[j - 1] = j as f64 * c[j];
                    }
                }
                Self::Hermite => {
                    for j in (1..=n).rev() {
                        der[j - 1] = 2.0 * j as f64 * c[j];
                    }
                }
                Self::Chebyshev => {
                    for j in (3..=n).rev() {
                        der[j - 1] = (2 * j) as f64 * c[j];
                        c[j - 2] += (j as f64 * c[j]) / (j as f64 - 2.0);
                    }
                    if n > 1 {
                        der[1] = 4.0 * c[2];
                    }
                    der[0] = c[1];
                }
                Self::Legendre => {
                    for j in (3..=n).rev() {
                        der[j - 1] = (2 * j - 1) as f64 * c[j];
                        c[j - 2] += c[j];
                    }
                    if n > 1 {
                        der[1] = 3.0 * c[2];
                    }
                    der[0] = c[1];
                }
                Self::Laguerre => {
                    for j in (2..=n).rev() {
                        der[j - 1] = -c[j];
                        c[j - 1] += c[j];
                    }
                    der[0] = -c[1];
                }
            }
            c = der;
        }
        c
    }

    pub(crate) fn integ(
        self,
        c: &[f64],
        m: usize,
        k: &[f64],
        lbnd: f64,
        scl: f64,
    ) -> Result<Vec<f64>> {
        if k.len() > m {
            return Err(NumError::value("Too many integration constants"));
        }
        let mut c = c.to_vec();
        if m == 0 {
            return Ok(c);
        }
        let mut k = k.to_vec();
        k.resize(m, 0.0);
        for ki in k {
            let n = c.len();
            for v in &mut c {
                *v *= scl;
            }
            if n == 1 && c[0] == 0.0 {
                c[0] += ki;
                continue;
            }
            let mut tmp = vec![0.0; n + 1];
            match self {
                Self::Polynomial => {
                    tmp[1] = c[0];
                    for j in 1..n {
                        tmp[j + 1] = c[j] / (j + 1) as f64;
                    }
                }
                Self::Chebyshev => {
                    tmp[1] = c[0];
                    if n > 1 {
                        tmp[2] = c[1] / 4.0;
                    }
                    for j in 2..n {
                        tmp[j + 1] = c[j] / (2 * (j + 1)) as f64;
                        tmp[j - 1] -= c[j] / (2 * (j - 1)) as f64;
                    }
                }
                Self::Legendre => {
                    tmp[1] = c[0];
                    if n > 1 {
                        tmp[2] = c[1] / 3.0;
                    }
                    for j in 2..n {
                        let t = c[j] / (2 * j + 1) as f64;
                        tmp[j + 1] = t;
                        tmp[j - 1] -= t;
                    }
                }
                Self::Laguerre => {
                    tmp[0] = c[0];
                    tmp[1] = -c[0];
                    for j in 1..n {
                        tmp[j] += c[j];
                        tmp[j + 1] = -c[j];
                    }
                }
                Self::Hermite => {
                    tmp[1] = c[0] / 2.0;
                    for j in 1..n {
                        tmp[j + 1] = c[j] / (2 * (j + 1)) as f64;
                    }
                }
                Self::HermiteE => {
                    tmp[1] = c[0];
                    for j in 1..n {
                        tmp[j + 1] = c[j] / (j + 1) as f64;
                    }
                }
            }
            tmp[0] += ki - self.val(lbnd, &tmp);
            c = tmp;
        }
        Ok(c)
    }

    pub(crate) fn fromroots(self, roots: &[f64]) -> Result<Vec<f64>> {
        if roots.is_empty() {
            return Ok(vec![1.0]);
        }
        let mut roots = roots.to_vec();
        roots.sort_by(f64::total_cmp);
        let mut p: Vec<Vec<f64>> = roots.iter().map(|&r| self.line(-r, 1.0)).collect();
        let mut n = p.len();
        while n > 1 {
            let (m, r) = (n / 2, n % 2);
            let mut tmp = (0..m)
                .map(|i| self.mul(&p[i], &p[i + m]))
                .collect::<Result<Vec<_>>>()?;
            if r == 1 {
                tmp[0] = self.mul(&tmp[0], &p[p.len() - 1])?;
            }
            p = tmp;
            n = m;
        }
        Ok(p.swap_remove(0))
    }

    pub(crate) fn companion(self, c: &[f64]) -> Result<Vec<Vec<f64>>> {
        let c = series(c)?;
        if c.len() < 2 {
            return Err(NumError::value(
                "Series must have maximum degree of at least 1.",
            ));
        }
        if c.len() == 2 {
            let v = match self {
                Self::Laguerre => 1.0 + c[0] / c[1],
                Self::Hermite => -0.5 * c[0] / c[1],
                _ => -c[0] / c[1],
            };
            return Ok(vec![vec![v]]);
        }
        let n = c.len() - 1;
        let mut mat = vec![vec![0.0; n]; n];
        let last = c[n];
        let head = &c[..n];
        let nf = n as f64;
        match self {
            Self::Polynomial => {
                for i in 1..n {
                    mat[i][i - 1] = 1.0;
                }
                for i in 0..n {
                    mat[i][n - 1] -= head[i] / last;
                }
            }
            Self::Chebyshev => {
                let scl: Vec<f64> = (0..n)
                    .map(|i| if i == 0 { 1.0 } else { 0.5_f64.sqrt() })
                    .collect();
                let mut top = vec![0.5; n - 1];
                top[0] = 0.5_f64.sqrt();
                for i in 0..n - 1 {
                    mat[i][i + 1] = top[i];
                    mat[i + 1][i] = top[i];
                }
                for i in 0..n {
                    mat[i][n - 1] -= head[i] / last * (scl[i] / scl[n - 1]) * 0.5;
                }
            }
            Self::Legendre => {
                let scl: Vec<f64> = (0..n).map(|i| 1.0 / ((2 * i + 1) as f64).sqrt()).collect();
                for i in 0..n - 1 {
                    let v = (i + 1) as f64 * scl[i] * scl[i + 1];
                    mat[i][i + 1] = v;
                    mat[i + 1][i] = v;
                }
                for i in 0..n {
                    mat[i][n - 1] -=
                        head[i] / last * (scl[i] / scl[n - 1]) * (nf / (2.0 * nf - 1.0));
                }
            }
            Self::Laguerre => {
                for i in 0..n - 1 {
                    mat[i][i + 1] = -((i + 1) as f64);
                    mat[i + 1][i] = -((i + 1) as f64);
                }
                for i in 0..n {
                    mat[i][i] = 2.0 * i as f64 + 1.0;
                    mat[i][n - 1] += head[i] / last * nf;
                }
            }
            Self::Hermite | Self::HermiteE => {
                let herm = self == Self::Hermite;
                let mut scl = vec![1.0; n];
                // scl = multiply.accumulate(hstack((1, 1/sqrt(k * (n-1..1))))) reversed
                let mut acc = 1.0;
                let mut cum = vec![1.0; n];
                for (i, slot) in cum.iter_mut().enumerate().skip(1) {
                    let k = (n - i) as f64;
                    acc *= 1.0 / if herm { (2.0 * k).sqrt() } else { k.sqrt() };
                    *slot = acc;
                }
                for i in 0..n {
                    scl[i] = cum[n - 1 - i];
                }
                for i in 0..n - 1 {
                    let v = if herm {
                        (0.5 * (i + 1) as f64).sqrt()
                    } else {
                        ((i + 1) as f64).sqrt()
                    };
                    mat[i][i + 1] = v;
                    mat[i + 1][i] = v;
                }
                for i in 0..n {
                    mat[i][n - 1] -= if herm {
                        scl[i] * head[i] / (2.0 * last)
                    } else {
                        scl[i] * head[i] / last
                    };
                }
            }
        }
        Ok(mat)
    }

    pub(crate) fn roots(self, c: &[f64]) -> Result<RealOrComplex> {
        let c = series(c)?;
        let one_root = |v: f64| Ok(RealOrComplex::Real(NdArray::from_values(vec![v])));
        let empty = || Ok(RealOrComplex::Real(NdArray::from_values(Vec::new())));
        if c.len() < 2 {
            return empty();
        }
        if c.len() == 2 {
            return one_root(match self {
                Self::Laguerre => 1.0 + c[0] / c[1],
                Self::Hermite => -0.5 * c[0] / c[1],
                _ => -c[0] / c[1],
            });
        }
        let mut m = self.companion(&c)?;
        if self != Self::Polynomial {
            m.reverse();
            for row in &mut m {
                row.reverse();
            }
        }
        let ev = linalg::eigvals(&crate::array2(m)?)?;
        let mut r = ev.to_vec();
        r.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
        let to_real = matches!(self, Self::Polynomial | Self::Laguerre | Self::Hermite);
        if to_real && r.iter().all(|z| z.im == 0.0) {
            return Ok(RealOrComplex::Real(NdArray::from_values(
                r.iter().map(|z| z.re).collect(),
            )));
        }
        Ok(RealOrComplex::Complex(
            NdArray::<Complex<f64>>::from_values(r),
        ))
    }

    pub(crate) fn fit(
        self,
        x: &[f64],
        y: &[f64],
        deg: &[usize],
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<(Vec<f64>, FitStatus)> {
        if deg.is_empty() {
            return Err(NumError::new(
                ErrorKind::Type,
                "deg must be an int or non-empty 1-D array of int",
            ));
        }
        if x.is_empty() {
            return Err(NumError::new(
                ErrorKind::Type,
                "expected non-empty vector for x",
            ));
        }
        if x.len() != y.len() {
            return Err(NumError::new(
                ErrorKind::Type,
                "expected x and y to have same length",
            ));
        }
        let mut deg = deg.to_vec();
        deg.sort_unstable();
        let lmax = deg[deg.len() - 1];
        let order = deg.len();
        let van = self.vander_flat(x, lmax);
        // lhs = van.T[deg]; rhs = y
        let mut cols: Vec<Vec<f64>> = deg
            .iter()
            .map(|&d| van[d..].iter().step_by(lmax + 1).copied().collect())
            .collect();
        let mut rhs = y.to_vec();
        if let Some(w) = w {
            if w.len() != x.len() {
                return Err(NumError::new(
                    ErrorKind::Type,
                    "expected x and w to have same length",
                ));
            }
            for col in &mut cols {
                for (v, wi) in col.iter_mut().zip(w) {
                    *v *= wi;
                }
            }
            for (v, wi) in rhs.iter_mut().zip(w) {
                *v *= wi;
            }
        }
        let rcond = rcond.unwrap_or(x.len() as f64 * f64::EPSILON);
        let scl: Vec<f64> = cols
            .iter()
            .map(|col| {
                let s = col.iter().map(|v| v * v).sum::<f64>().sqrt();
                if s == 0.0 { 1.0 } else { s }
            })
            .collect();
        let n = x.len();
        let a = NdArray::from_fn(&[n, order], |ix| cols[ix[1]][ix[0]] / scl[ix[1]]);
        let b = NdArray::from_vec(rhs, &[n, 1])?;
        let sol = linalg::lstsq(&a, &b, Some(rcond))?;
        let coef_scaled = sol.solution.to_vec(); // order x 1
        let mut c = vec![0.0; lmax + 1];
        for (i, &d) in deg.iter().enumerate() {
            c[d] = coef_scaled[i] / scl[i];
        }
        Ok((
            c,
            FitStatus {
                residuals: sol.residuals.to_vec(),
                rank: sol.rank,
                singular_values: sol.singular_values.to_vec(),
                rcond,
            },
        ))
    }
}

widened! {
    /// [`Kind::vals`] into `out`, one value per point of `x`.
    fn eval_blocks(kind: Kind, x: &[f64], c: &[f64], out: &mut [f64]) {
        // Horner's scheme carries one value a point and each of its steps waits for the one before, so it takes a longer
        // block to keep the arithmetic units busy; the other bases carry two, and twice as long would not fit the registers.
        if kind == Kind::Polynomial {
            eval_in::<64>(kind, x, c, out);
        } else {
            eval_in::<32>(kind, x, c, out);
        }
    }
}

/// [`eval_blocks`] in blocks of `L` points.
#[inline(always)]
fn eval_in<const L: usize>(kind: Kind, x: &[f64], c: &[f64], out: &mut [f64]) {
    let (blocks, rest) = x.as_chunks::<L>();
    let (to, to_rest) = out.as_chunks_mut::<L>();
    for (xs, ys) in blocks.iter().zip(to) {
        kind.val_block(xs, c, ys);
    }
    if !rest.is_empty() {
        // the last points, in a block filled up with zeros
        let mut xs = [0.0; L];
        xs[..rest.len()].copy_from_slice(rest);
        let mut ys = [0.0; L];
        kind.val_block(&xs, c, &mut ys);
        to_rest.copy_from_slice(&ys[..rest.len()]);
    }
}

fn normed_hermite_n(x: f64, n: usize, probabilists: bool) -> f64 {
    let base = if probabilists {
        1.0 / (2.0 * std::f64::consts::PI).sqrt().sqrt()
    } else {
        1.0 / std::f64::consts::PI.sqrt().sqrt()
    };
    if n == 0 {
        return base;
    }
    let (mut c0, mut c1) = (0.0, base);
    let mut nd = n as f64;
    for _ in 0..n - 1 {
        let tmp = c0;
        c0 = -c1 * ((nd - 1.0) / nd).sqrt();
        c1 = tmp
            + c1 * x
                * if probabilists {
                    (1.0 / nd).sqrt()
                } else {
                    (2.0 / nd).sqrt()
                };
        nd -= 1.0;
    }
    if probabilists {
        c0 + c1 * x
    } else {
        c0 + c1 * x * 2.0_f64.sqrt()
    }
}

impl Kind {
    pub(crate) fn gauss(self, deg: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        if deg == 0 {
            return Err(NumError::value("deg must be a positive integer"));
        }
        let mut unit = vec![0.0; deg];
        unit.push(1.0);
        let m = crate::array2(self.companion(&unit)?)?;
        let mut x = linalg::eigvalsh(&m, 'L')?.to_vec();
        let n = deg;
        let max_abs = |v: &[f64]| v.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        let (w, x) = match self {
            Self::Legendre => {
                let dy: Vec<f64> = x.iter().map(|&v| self.val(v, &unit)).collect();
                let dc = self.der(&unit, 1, 1.0);
                let df: Vec<f64> = x.iter().map(|&v| self.val(v, &dc)).collect();
                for i in 0..n {
                    x[i] -= dy[i] / df[i];
                }
                let mut fm: Vec<f64> = x.iter().map(|&v| self.val(v, &unit[1..])).collect();
                let s = max_abs(&fm);
                fm.iter_mut().for_each(|v| *v /= s);
                let mut df = df;
                let s = max_abs(&df);
                df.iter_mut().for_each(|v| *v /= s);
                let mut w: Vec<f64> = fm.iter().zip(&df).map(|(a, b)| 1.0 / (a * b)).collect();
                symmetrize(&mut w, &mut x);
                let sum: f64 = w.iter().sum();
                w.iter_mut().for_each(|v| *v *= 2.0 / sum);
                (w, x)
            }
            Self::Laguerre => {
                let dy: Vec<f64> = x.iter().map(|&v| self.val(v, &unit)).collect();
                let dc = self.der(&unit, 1, 1.0);
                let df: Vec<f64> = x.iter().map(|&v| self.val(v, &dc)).collect();
                for i in 0..n {
                    x[i] -= dy[i] / df[i];
                }
                let mut fm: Vec<f64> = x.iter().map(|&v| self.val(v, &unit[1..])).collect();
                let s = max_abs(&fm);
                fm.iter_mut().for_each(|v| *v /= s);
                let mut df = df;
                let s = max_abs(&df);
                df.iter_mut().for_each(|v| *v /= s);
                let mut w: Vec<f64> = fm.iter().zip(&df).map(|(a, b)| 1.0 / (a * b)).collect();
                let sum: f64 = w.iter().sum();
                w.iter_mut().for_each(|v| *v /= sum);
                (w, x)
            }
            Self::Hermite | Self::HermiteE => {
                let p = self == Self::HermiteE;
                let nf = n as f64;
                let dy: Vec<f64> = x.iter().map(|&v| normed_hermite_n(v, n, p)).collect();
                let df: Vec<f64> = x
                    .iter()
                    .map(|&v| {
                        normed_hermite_n(v, n - 1, p)
                            * if p { nf.sqrt() } else { (2.0 * nf).sqrt() }
                    })
                    .collect();
                for i in 0..n {
                    x[i] -= dy[i] / df[i];
                }
                let mut fm: Vec<f64> = x.iter().map(|&v| normed_hermite_n(v, n - 1, p)).collect();
                let s = max_abs(&fm);
                fm.iter_mut().for_each(|v| *v /= s);
                let mut w: Vec<f64> = fm.iter().map(|a| 1.0 / (a * a)).collect();
                symmetrize(&mut w, &mut x);
                let sum: f64 = w.iter().sum();
                let total = if p {
                    (2.0 * std::f64::consts::PI).sqrt()
                } else {
                    std::f64::consts::PI.sqrt()
                };
                w.iter_mut().for_each(|v| *v *= total / sum);
                (w, x)
            }
            _ => return Err(NumError::value("no Gauss quadrature for this basis")),
        };
        Ok((x, w))
    }

    pub(crate) fn weight(self, x: f64) -> f64 {
        match self {
            Self::Polynomial | Self::Legendre => x * 0.0 + 1.0,
            Self::Chebyshev => 1.0 / ((1.0 + x).sqrt() * (1.0 - x).sqrt()),
            Self::Laguerre => (-x).exp(),
            Self::Hermite => (-(x * x)).exp(),
            Self::HermiteE => (-0.5 * (x * x)).exp(),
        }
    }

    /// Coefficients in the power basis from this basis (`cheb2poly` and the like).
    pub(crate) fn to_poly(self, c: &[f64]) -> Result<Vec<f64>> {
        let c = series(c)?;
        let n = c.len();
        let p = Self::Polynomial;
        let mulx = |v: &[f64]| p.mulx(v);
        if self == Self::Polynomial {
            return Ok(c);
        }
        if n < if matches!(self, Self::Chebyshev | Self::Legendre) {
            3
        } else {
            2
        } && self != Self::Laguerre
            && self != Self::Hermite
            && self != Self::HermiteE
            || n == 1
        {
            return Ok(c);
        }
        if n == 2 && matches!(self, Self::Hermite) {
            let mut c = c;
            c[1] *= 2.0;
            return Ok(c);
        }
        if n == 2 && matches!(self, Self::HermiteE) {
            return Ok(c);
        }
        let (mut c0, mut c1) = (vec![c[n - 2]], vec![c[n - 1]]);
        for i in (2..n).rev() {
            let tmp = c0;
            let fi = i as f64;
            match self {
                Self::Chebyshev => {
                    c0 = sub(&[c[i - 2]], &c1)?;
                    c1 = add(&tmp, &scaled(&mulx(&c1)?, |v| v * 2.0))?;
                }
                Self::Legendre => {
                    c0 = sub(&[c[i - 2]], &scaled(&c1, |v| v * (fi - 1.0) / fi))?;
                    c1 = add(&tmp, &scaled(&mulx(&c1)?, |v| v * (2.0 * fi - 1.0) / fi))?;
                }
                Self::Laguerre => {
                    c0 = sub(&[c[i - 2]], &scaled(&c1, |v| v * (fi - 1.0) / fi))?;
                    let inner = sub(&scaled(&c1, |v| (2.0 * fi - 1.0) * v), &mulx(&c1)?)?;
                    c1 = add(&tmp, &scaled(&inner, |v| v / fi))?;
                }
                Self::Hermite => {
                    c0 = sub(&[c[i - 2]], &scaled(&c1, |v| v * (2.0 * (fi - 1.0))))?;
                    c1 = add(&tmp, &scaled(&mulx(&c1)?, |v| v * 2.0))?;
                }
                _ => {
                    c0 = sub(&[c[i - 2]], &scaled(&c1, |v| v * (fi - 1.0)))?;
                    c1 = add(&tmp, &mulx(&c1)?)?;
                }
            }
        }
        match self {
            Self::Laguerre => add(&c0, &sub(&c1, &mulx(&c1)?)?),
            Self::Hermite => add(&c0, &scaled(&mulx(&c1)?, |v| v * 2.0)),
            _ => add(&c0, &mulx(&c1)?),
        }
    }

    /// Coefficients in this basis from the power basis (`poly2cheb` and the like).
    pub(crate) fn power_to_basis(self, pol: &[f64]) -> Result<Vec<f64>> {
        let pol = series(pol)?;
        let mut res = vec![0.0];
        for &p in pol.iter().rev() {
            res = add(&self.mulx(&res)?, &[p])?;
        }
        Ok(res)
    }
}

fn symmetrize(w: &mut [f64], x: &mut [f64]) {
    let n = w.len();
    let wr: Vec<f64> = w.iter().rev().copied().collect();
    let xr: Vec<f64> = x.iter().rev().copied().collect();
    for i in 0..n {
        w[i] = (w[i] + wr[i]) / 2.0;
        x[i] = (x[i] - xr[i]) / 2.0;
    }
}

#[cfg(test)]
mod vander_tests {
    use super::*;

    /// One row of the recurrence, as it was first written.
    fn row(kind: Kind, x: f64, deg: usize) -> Vec<f64> {
        let mut v = vec![0.0; deg + 1];
        v[0] = x * 0.0 + 1.0;
        if deg > 0 {
            v[1] = match kind {
                Kind::Laguerre => 1.0 - x,
                Kind::Hermite => x * 2.0,
                _ => x,
            };
            for i in 2..=deg {
                let k = i as f64;
                v[i] = match kind {
                    Kind::Polynomial => v[i - 1] * x,
                    Kind::Chebyshev => v[i - 1] * (2.0 * x) - v[i - 2],
                    Kind::Legendre => (v[i - 1] * x * (2.0 * k - 1.0) - v[i - 2] * (k - 1.0)) / k,
                    Kind::Laguerre => (v[i - 1] * (2.0 * k - 1.0 - x) - v[i - 2] * (k - 1.0)) / k,
                    Kind::Hermite => v[i - 1] * (x * 2.0) - v[i - 2] * (2.0 * (k - 1.0)),
                    Kind::HermiteE => v[i - 1] * x - v[i - 2] * (k - 1.0),
                };
            }
        }
        v
    }

    #[test]
    fn vander_by_blocks_is_the_recurrence_to_the_bit() {
        for kind in [
            Kind::Polynomial,
            Kind::Chebyshev,
            Kind::Legendre,
            Kind::Laguerre,
            Kind::Hermite,
            Kind::HermiteE,
        ] {
            for n in [0, 1, 255, 256, 257, 700] {
                let xs: Vec<f64> = (0..n)
                    .map(|i| ((i * 37) % 101) as f64 / 50.0 - 1.0)
                    .collect();
                for deg in [0, 1, 2, 5, 12] {
                    let flat = kind.vander_flat(&xs, deg);
                    assert_eq!(flat.len(), n * (deg + 1));
                    for (r, &x) in xs.iter().enumerate() {
                        let want = row(kind, x, deg);
                        assert!(
                            flat[r * (deg + 1)..(r + 1) * (deg + 1)]
                                .iter()
                                .zip(&want)
                                .all(|(g, w)| g.to_bits() == w.to_bits()),
                            "{kind:?} n {n} deg {deg} row {r}"
                        );
                    }
                    let rows = kind.vander(&xs, deg);
                    assert_eq!(rows.len(), n);
                }
            }
        }
        let nan = Kind::Chebyshev.vander_flat(&[f64::NAN, f64::INFINITY], 3);
        assert!(nan[0].is_nan() && nan[4].is_nan());
    }
}

#[cfg(test)]
mod vals_tests {
    use super::*;

    #[test]
    fn block_evaluation_is_the_evaluation_of_each_point() {
        let kinds = [
            Kind::Polynomial,
            Kind::Chebyshev,
            Kind::Legendre,
            Kind::Laguerre,
            Kind::Hermite,
            Kind::HermiteE,
        ];
        for kind in kinds {
            for terms in [1, 2, 3, 4, 21] {
                let c: Vec<f64> = (0..terms)
                    .map(|i| 1.0 / (f64::from(i) + 0.7) - 0.4)
                    .collect();
                for n in [0_u32, 1, 31, 32, 33, 63, 64, 65, 100] {
                    let mut x: Vec<f64> =
                        (0..n).map(|i| (f64::from(i) * 0.37).sin() * 3.0).collect();
                    if let [first, .., last] = &mut x[..] {
                        (*first, *last) = (f64::NAN, f64::INFINITY);
                    }
                    let got = kind.vals(&x, &c);
                    assert_eq!(got.len(), x.len());
                    for (&g, &x) in got.iter().zip(&x) {
                        let want = kind.val(x, &c);
                        assert!(
                            g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                            "{kind:?} {terms} {n} {x}: {g} {want}"
                        );
                    }
                }
            }
        }
    }
}
