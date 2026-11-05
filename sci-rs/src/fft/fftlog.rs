//! The fast Hankel transform of `scipy.fft` (FFTLog): `fht`, `ifht` and `fhtoffset`.

use std::f64::consts::{LN_2, PI};

use num_core::Complex;
use num_rs::ndarray::NdArray;

use super::{Norm, irfft, rfft};
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

type C = Complex<f64>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The coefficients `u` of the transform (`scipy.fft.fhtcoeff`): the first `n / 2 + 1` terms.
fn fhtcoeff(n: usize, dln: f64, mu: f64, offset: f64, bias: f64, inverse: bool) -> Vec<C> {
    let (lnkr, q) = (offset, bias);
    let xp = (mu + 1.0 + q) / 2.0;
    let xm = (mu + 1.0 - q) / 2.0;
    let half = n / 2;
    let top = PI * half as f64 / (n as f64 * dln);
    let mut u: Vec<C> = (0..=half)
        .map(|k| {
            let y = if half == 0 {
                0.0
            } else {
                top * k as f64 / half as f64
            };
            let v = sp::loggamma_complex(C { re: xm, im: y });
            let w = sp::loggamma_complex(C { re: xp, im: y });
            let yy = y * 2.0 * (LN_2 - lnkr);
            let (re, im) = (w.re - v.re + LN_2 * q, w.im + v.im + yy);
            let m = re.exp();
            C {
                re: m * im.cos(),
                im: m * im.sin(),
            }
        })
        .collect();
    if n.is_multiple_of(2) {
        let last = u.len() - 1;
        u[last].im = 0.0;
    }
    if !u[0].re.is_finite() || !u[0].im.is_finite() {
        u[0] = C {
            re: 2.0_f64.powf(q) * sp::poch(xm, xp - xm),
            im: 0.0,
        };
    }
    if u[0].re.is_infinite() && !inverse {
        u[0] = C { re: 0.0, im: 0.0 };
    } else if u[0].re == 0.0 && u[0].im == 0.0 && inverse {
        u[0] = C {
            re: f64::INFINITY,
            im: 0.0,
        };
    }
    u
}

fn fhtq(a: &[f64], u: &[C], inverse: bool) -> Result<Vec<f64>> {
    let n = a.len();
    let spec = rfft(&NdArray::from_values(a.to_vec()), None, -1, Norm::Backward)?.to_vec();
    let prod: Vec<C> = spec
        .iter()
        .zip(u)
        .map(|(s, c)| {
            if !inverse {
                C {
                    re: s.re * c.re - s.im * c.im,
                    im: s.re * c.im + s.im * c.re,
                }
            } else if c.re.is_infinite() {
                C { re: 0.0, im: 0.0 }
            } else {
                // s / conj(c)
                let d = c.re * c.re + c.im * c.im;
                C {
                    re: (s.re * c.re - s.im * c.im) / d,
                    im: (s.im * c.re + s.re * c.im) / d,
                }
            }
        })
        .collect();
    let mut out = irfft(&NdArray::from_values(prod), Some(n), -1, Norm::Backward)?.to_vec();
    out.reverse();
    Ok(out)
}

/// `scipy.fft.fht(a, dln, mu, offset, bias)`: the fast Hankel transform of the logarithmically spaced sequence `a`.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn fht(a: &[f64], dln: f64, mu: f64, offset: f64, bias: f64) -> Result<Vec<f64>> {
    let n = a.len();
    if n == 0 {
        return Err(value_error("the input must not be empty"));
    }
    let jc = (n as f64 - 1.0) / 2.0;
    let biased: Vec<f64> = if bias == 0.0 {
        a.to_vec()
    } else {
        a.iter()
            .enumerate()
            .map(|(j, v)| v * (-bias * (j as f64 - jc) * dln).exp())
            .collect()
    };
    let u = fhtcoeff(n, dln, mu, offset, bias, false);
    let mut out = fhtq(&biased, &u, false)?;
    if bias != 0.0 {
        for (j, v) in out.iter_mut().enumerate() {
            *v *= (-bias * ((j as f64 - jc) * dln + offset)).exp();
        }
    }
    Ok(out)
}

/// `scipy.fft.ifht(A, dln, mu, offset, bias)`: the inverse fast Hankel transform.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn ifht(a: &[f64], dln: f64, mu: f64, offset: f64, bias: f64) -> Result<Vec<f64>> {
    let n = a.len();
    if n == 0 {
        return Err(value_error("the input must not be empty"));
    }
    let jc = (n as f64 - 1.0) / 2.0;
    let biased: Vec<f64> = if bias == 0.0 {
        a.to_vec()
    } else {
        a.iter()
            .enumerate()
            .map(|(j, v)| v * (bias * ((j as f64 - jc) * dln + offset)).exp())
            .collect()
    };
    let u = fhtcoeff(n, dln, mu, offset, bias, true);
    let mut out = fhtq(&biased, &u, true)?;
    if bias != 0.0 {
        for (j, v) in out.iter_mut().enumerate() {
            *v /= (-bias * (j as f64 - jc) * dln).exp();
        }
    }
    Ok(out)
}

/// `scipy.fft.fhtoffset(dln, mu, initial, bias)`: the offset near `initial` that makes the transform a (nearly) exact
/// unitary-like round trip.
#[must_use]
pub fn fhtoffset(dln: f64, mu: f64, initial: f64, bias: f64) -> f64 {
    let (lnkr, q) = (initial, bias);
    let xp = (mu + 1.0 + q) / 2.0;
    let xm = (mu + 1.0 - q) / 2.0;
    let y = PI / (2.0 * dln);
    let zp = sp::loggamma_complex(C { re: xp, im: y });
    let zm = sp::loggamma_complex(C { re: xm, im: y });
    let arg = (LN_2 - lnkr) / dln + (zp.im + zm.im) / PI;
    // numpy's round: half to even
    let r = arg.round();
    let r = if (arg - arg.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - arg.signum()
    } else {
        r
    };
    lnkr + (arg - r) * dln
}
