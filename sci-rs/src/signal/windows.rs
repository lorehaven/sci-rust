//! `scipy.signal.windows`: window functions, and `get_window`.

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

/// `numpy.linspace(start, stop, num)`.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / (num as f64 - 1.0);
    let mut v: Vec<f64> = (0..num).map(|i| start + i as f64 * step).collect();
    v[num - 1] = stop;
    v
}

/// Extends the length by one for a periodic window, and truncates it afterwards.
fn with_symmetry(m: usize, sym: bool, f: impl FnOnce(usize) -> Vec<f64>) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    if sym {
        f(m)
    } else {
        let mut w = f(m + 1);
        w.truncate(m);
        w
    }
}

/// `scipy.signal.windows.general_cosine(M, a, sym)`.
#[must_use]
pub fn general_cosine(m: usize, a: &[f64], sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        linspace(-PI, PI, m)
            .iter()
            .map(|&fac| {
                a.iter()
                    .enumerate()
                    .map(|(k, ak)| ak * (k as f64 * fac).cos())
                    .sum::<f64>()
            })
            .collect()
    })
}

/// `boxcar(M)`: the rectangular window.
#[must_use]
pub fn boxcar(m: usize, _sym: bool) -> Vec<f64> {
    vec![1.0; m]
}

/// `triang(M)`.
#[must_use]
pub fn triang(m: usize, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let half = m.div_ceil(2);
        let mf = m as f64;
        if m % 2 == 0 {
            let w: Vec<f64> = (1..=half).map(|n| (2.0 * n as f64 - 1.0) / mf).collect();
            let mut out = w.clone();
            out.extend(w.iter().rev());
            out
        } else {
            let w: Vec<f64> = (1..=half).map(|n| 2.0 * n as f64 / (mf + 1.0)).collect();
            let mut out = w.clone();
            out.extend(w[..w.len() - 1].iter().rev());
            out
        }
    })
}

/// `parzen(M)`.
#[must_use]
pub fn parzen(m: usize, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let mf = m as f64;
        let n: Vec<f64> = (0..m).map(|i| -(mf - 1.0) / 2.0 + i as f64).collect();
        let lim = (mf - 1.0) / 4.0;
        let wa: Vec<f64> = n
            .iter()
            .filter(|v| **v < -lim)
            .map(|v| 2.0 * (1.0 - v.abs() / (mf / 2.0)).powi(3))
            .collect();
        let wb: Vec<f64> = n
            .iter()
            .filter(|v| v.abs() <= lim)
            .map(|v| {
                1.0 - 6.0 * (v.abs() / (mf / 2.0)).powi(2) + 6.0 * (v.abs() / (mf / 2.0)).powi(3)
            })
            .collect();
        let mut out = wa.clone();
        out.extend(&wb);
        out.extend(wa.iter().rev());
        out
    })
}

/// `bohman(M)`.
#[must_use]
pub fn bohman(m: usize, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let lin = linspace(-1.0, 1.0, m);
        let mut out = vec![0.0];
        out.extend(lin[1..m - 1].iter().map(|v| {
            let fac = v.abs();
            (1.0 - fac) * (PI * fac).cos() + 1.0 / PI * (PI * fac).sin()
        }));
        out.push(0.0);
        out
    })
}

/// `blackman(M)`.
#[must_use]
pub fn blackman(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(m, &[0.42, 0.50, 0.08], sym)
}

/// `nuttall(M)`.
#[must_use]
pub fn nuttall(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(
        m,
        &[0.363_581_9, 0.489_177_5, 0.136_599_5, 0.010_641_1],
        sym,
    )
}

/// `blackmanharris(M)`.
#[must_use]
pub fn blackmanharris(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(m, &[0.358_75, 0.488_29, 0.141_28, 0.011_68], sym)
}

/// `flattop(M)`.
#[must_use]
pub fn flattop(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(
        m,
        &[
            0.215_578_95,
            0.416_631_58,
            0.277_263_158,
            0.083_578_947,
            0.006_947_368,
        ],
        sym,
    )
}

/// `bartlett(M)`.
#[must_use]
pub fn bartlett(m: usize, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let mf = m as f64;
        (0..m)
            .map(|i| {
                let n = i as f64;
                if n <= (mf - 1.0) / 2.0 {
                    2.0 * n / (mf - 1.0)
                } else {
                    2.0 - 2.0 * n / (mf - 1.0)
                }
            })
            .collect()
    })
}

/// `hann(M)`.
#[must_use]
pub fn hann(m: usize, sym: bool) -> Vec<f64> {
    general_hamming(m, 0.5, sym)
}

/// `general_hamming(M, alpha)`.
#[must_use]
pub fn general_hamming(m: usize, alpha: f64, sym: bool) -> Vec<f64> {
    general_cosine(m, &[alpha, 1.0 - alpha], sym)
}

/// `hamming(M)`.
#[must_use]
pub fn hamming(m: usize, sym: bool) -> Vec<f64> {
    general_hamming(m, 0.54, sym)
}

/// `cosine(M)`.
#[must_use]
pub fn cosine(m: usize, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        (0..m)
            .map(|i| (PI / m as f64 * (i as f64 + 0.5)).sin())
            .collect()
    })
}

/// `exponential(M, center, tau)`.
#[must_use]
pub fn exponential(m: usize, center: Option<f64>, tau: f64, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let c = center.unwrap_or((m as f64 - 1.0) / 2.0);
        (0..m)
            .map(|i| (-(i as f64 - c).abs() / tau).exp())
            .collect()
    })
}

/// `tukey(M, alpha)`: the tapered cosine window.
#[must_use]
pub fn tukey(m: usize, alpha: f64, sym: bool) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    if alpha <= 0.0 {
        return vec![1.0; m];
    }
    if alpha >= 1.0 {
        return hann(m, sym);
    }
    with_symmetry(m, sym, |m| {
        let mf = m as f64;
        let width = (alpha * (mf - 1.0) / 2.0).floor() as usize;
        (0..m)
            .map(|i| {
                let n = i as f64;
                if i <= width {
                    0.5 * (1.0 + (PI * (-1.0 + 2.0 * n / alpha / (mf - 1.0))).cos())
                } else if i < m - width - 1 {
                    1.0
                } else {
                    0.5 * (1.0 + (PI * (-2.0 / alpha + 1.0 + 2.0 * n / alpha / (mf - 1.0))).cos())
                }
            })
            .collect()
    })
}

/// `kaiser(M, beta)`.
#[must_use]
pub fn kaiser(m: usize, beta: f64, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let alpha = (m as f64 - 1.0) / 2.0;
        (0..m)
            .map(|i| {
                let r = (i as f64 - alpha) / alpha;
                sp::iv(0.0, beta * (1.0 - r * r).sqrt()) / sp::iv(0.0, beta)
            })
            .collect()
    })
}

/// `gaussian(M, std)`.
#[must_use]
pub fn gaussian(m: usize, std: f64, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let sig2 = 2.0 * std * std;
        (0..m)
            .map(|i| (-(i as f64 - (m as f64 - 1.0) / 2.0).powi(2) / sig2).exp())
            .collect()
    })
}

/// `general_gaussian(M, p, sig)`.
#[must_use]
pub fn general_gaussian(m: usize, p: f64, sig: f64, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        (0..m)
            .map(|i| {
                (-0.5
                    * ((i as f64 - (m as f64 - 1.0) / 2.0) / sig)
                        .abs()
                        .powf(2.0 * p))
                .exp()
            })
            .collect()
    })
}

/// `lanczos(M)`: the sinc window.
#[must_use]
pub fn lanczos(m: usize, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        let sinc = |x: f64| {
            if x == 0.0 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            }
        };
        linspace(0.0, 2.0, m)
            .iter()
            .map(|&x| sinc(x - 1.0))
            .collect()
    })
}

/// `barthann(M)`: the modified Bartlett-Hann window.
#[must_use]
pub fn barthann(m: usize, sym: bool) -> Vec<f64> {
    with_symmetry(m, sym, |m| {
        (0..m)
            .map(|i| {
                let fac = (i as f64 / (m as f64 - 1.0) - 0.5).abs();
                0.62 - 0.48 * fac + 0.38 * (2.0 * PI * fac).cos()
            })
            .collect()
    })
}

/// A window by name with its parameters, for [`get_window`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Window {
    /// Rectangular.
    Boxcar,
    /// Triangular.
    Triang,
    /// Parzen.
    Parzen,
    /// Bohman.
    Bohman,
    /// Blackman.
    Blackman,
    /// Nuttall.
    Nuttall,
    /// Blackman-Harris.
    Blackmanharris,
    /// Flat top.
    Flattop,
    /// Bartlett.
    Bartlett,
    /// Hann.
    Hann,
    /// Hamming.
    Hamming,
    /// Cosine.
    Cosine,
    /// Lanczos.
    Lanczos,
    /// Bartlett-Hann.
    Barthann,
    /// Tukey with the taper fraction.
    Tukey(f64),
    /// Kaiser with `beta`.
    Kaiser(f64),
    /// Gaussian with the standard deviation.
    Gaussian(f64),
    /// Generalised Gaussian with `p` and `sigma`.
    GeneralGaussian(f64, f64),
    /// Exponential with `tau` (centred).
    Exponential(f64),
    /// Dolph-Chebyshev with the attenuation in dB.
    Chebwin(f64),
    /// Taylor with `nbar`, the sidelobe level in dB and whether to normalise the peak to one.
    Taylor(usize, f64, bool),
    /// Kaiser-Bessel derived with `beta` (symmetric only).
    KaiserBesselDerived(f64),
    /// The first discrete prolate spheroidal sequence with the time-half-bandwidth product.
    Dpss(f64),
}

/// `scipy.signal.get_window(window, Nx, fftbins)`: a periodic window if `fftbins`, a symmetric one otherwise.
///
/// # Errors
/// None at present (kept as `Result` for the windows that need parameters).
pub fn get_window(window: Window, nx: usize, fftbins: bool) -> Result<Vec<f64>> {
    let sym = !fftbins;
    Ok(match window {
        Window::Boxcar => boxcar(nx, sym),
        Window::Triang => triang(nx, sym),
        Window::Parzen => parzen(nx, sym),
        Window::Bohman => bohman(nx, sym),
        Window::Blackman => blackman(nx, sym),
        Window::Nuttall => nuttall(nx, sym),
        Window::Blackmanharris => blackmanharris(nx, sym),
        Window::Flattop => flattop(nx, sym),
        Window::Bartlett => bartlett(nx, sym),
        Window::Hann => hann(nx, sym),
        Window::Hamming => hamming(nx, sym),
        Window::Cosine => cosine(nx, sym),
        Window::Lanczos => lanczos(nx, sym),
        Window::Barthann => barthann(nx, sym),
        Window::Tukey(a) => tukey(nx, a, sym),
        Window::Kaiser(b) => kaiser(nx, b, sym),
        Window::Gaussian(s) => gaussian(nx, s, sym),
        Window::GeneralGaussian(p, s) => general_gaussian(nx, p, s, sym),
        Window::Exponential(t) => exponential(nx, None, t, sym),
        Window::Chebwin(at) => chebwin(nx, at, sym)?,
        Window::Taylor(nbar, sll, norm) => taylor(nx, nbar, sll, norm, sym),
        Window::KaiserBesselDerived(beta) => kaiser_bessel_derived(nx, beta, sym)?,
        Window::Dpss(nw) => dpss(nx, nw, None, sym, DpssNorm::Approximate)?
            .into_iter()
            .next()
            .unwrap_or_default(),
    })
}

fn window_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.signal.windows.chebwin(M, at, sym)`: the Dolph-Chebyshev window with sidelobes `at` dB down.
///
/// # Errors
/// None for valid input (an FFT failure is passed on).
pub fn chebwin(m: usize, at: f64, sym: bool) -> Result<Vec<f64>> {
    if m <= 1 {
        return Ok(vec![1.0; m]);
    }
    let n_ext = if sym { m } else { m + 1 };
    let order = n_ext as f64 - 1.0;
    let beta = (1.0 / order * (10f64.powf(at.abs() / 20.0)).acosh()).cosh();
    let mf = n_ext as f64;
    let p: Vec<f64> = (0..n_ext)
        .map(|k| {
            let x = beta * (PI * k as f64 / mf).cos();
            if x > 1.0 {
                (order * x.acosh()).cosh()
            } else if x < -1.0 {
                (1.0 - 2.0 * (order % 2.0)) * (order * (-x).acosh()).cosh()
            } else {
                (order * x.acos()).cos()
            }
        })
        .collect();
    let mut w: Vec<f64>;
    if n_ext % 2 == 1 {
        let spec = fft::fft(
            &NdArray::from_values(
                p.iter()
                    .map(|&v| Complex { re: v, im: 0.0 })
                    .collect::<Vec<_>>(),
            ),
            None,
            -1,
            Norm::Backward,
        )?
        .to_vec();
        let n = n_ext.div_ceil(2);
        let half: Vec<f64> = spec[..n].iter().map(|z| z.re).collect();
        w = half[1..].iter().rev().copied().collect();
        w.extend_from_slice(&half);
    } else {
        let shifted: Vec<Complex<f64>> = p
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let ang = PI / mf * k as f64;
                Complex {
                    re: v * ang.cos(),
                    im: v * ang.sin(),
                }
            })
            .collect();
        let spec = crate::fft::take(fft::fft(
            &NdArray::from_values(shifted),
            None,
            -1,
            Norm::Backward,
        )?);
        let n = n_ext / 2 + 1;
        let re: Vec<f64> = spec.iter().map(|z| z.re).collect();
        w = re[1..n].iter().rev().copied().collect();
        w.extend_from_slice(&re[1..n]);
    }
    let peak = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    w.iter_mut().for_each(|v| *v /= peak);
    w.truncate(m);
    Ok(w)
}

/// `scipy.signal.windows.taylor(M, nbar, sll, norm, sym)`: the Taylor window.
#[must_use]
pub fn taylor(m: usize, nbar: usize, sll: f64, norm: bool, sym: bool) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let n_ext = if sym { m } else { m + 1 };
    let mf = n_ext as f64;
    let b = 10f64.powf(sll / 20.0);
    let a = b.acosh() / PI;
    let s2 = (nbar * nbar) as f64 / (a * a + (nbar as f64 - 0.5).powi(2));
    let ma: Vec<f64> = (1..nbar).map(|v| v as f64).collect();
    let fm: Vec<f64> = (0..ma.len())
        .map(|mi| {
            let sign = if mi % 2 == 0 { 1.0 } else { -1.0 };
            let m2 = ma[mi] * ma[mi];
            let numer: f64 = sign
                * ma.iter()
                    .map(|&k| 1.0 - m2 / s2 / (a * a + (k - 0.5).powi(2)))
                    .product::<f64>();
            let before: f64 = (0..mi).map(|j| 1.0 - m2 / (ma[j] * ma[j])).product();
            let after: f64 = (mi + 1..ma.len())
                .map(|j| 1.0 - m2 / (ma[j] * ma[j]))
                .product();
            numer / (2.0 * before * after)
        })
        .collect();
    let w_at = |n: f64| -> f64 {
        1.0 + 2.0
            * ma.iter()
                .zip(&fm)
                .map(|(&k, &f)| f * (2.0 * PI * k * (n - mf / 2.0 + 0.5) / mf).cos())
                .sum::<f64>()
    };
    let mut w: Vec<f64> = (0..n_ext).map(|n| w_at(n as f64)).collect();
    if norm {
        let scale = 1.0 / w_at((mf - 1.0) / 2.0);
        w.iter_mut().for_each(|v| *v *= scale);
    }
    w.truncate(m);
    w
}

/// `scipy.signal.windows.kaiser_bessel_derived(M, beta, sym)`.
///
/// # Errors
/// `ValueError` for a periodic window or an odd length.
pub fn kaiser_bessel_derived(m: usize, beta: f64, sym: bool) -> Result<Vec<f64>> {
    if !sym {
        return Err(window_error(
            "Kaiser-Bessel Derived windows are only defined for symmetric shapes",
        ));
    }
    if m < 1 {
        return Ok(Vec::new());
    }
    if m % 2 == 1 {
        return Err(window_error(
            "Kaiser-Bessel Derived windows are only defined for even number of points",
        ));
    }
    let k = kaiser(m / 2 + 1, beta, true);
    let mut csum = Vec::with_capacity(k.len());
    let mut run = 0.0;
    for v in &k {
        run += v;
        csum.push(run);
    }
    let total = csum[csum.len() - 1];
    let half: Vec<f64> = csum[..csum.len() - 1]
        .iter()
        .map(|c| (c / total).sqrt())
        .collect();
    let mut w = half.clone();
    w.extend(half.iter().rev());
    Ok(w)
}

/// The normalisation of [`dpss`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpssNorm {
    /// Unit energy.
    Two,
    /// Peak one, with the approximate correction for an even length.
    Approximate,
    /// Peak one, with the exact sub-sample correction for an even length.
    Subsample,
}

/// `scipy.signal.windows.dpss(M, NW, Kmax, sym, norm)`: the first `Kmax` (one if `None`) discrete prolate spheroidal sequences,
/// one window per row.
///
/// # Errors
/// `ValueError` for `NW` outside `(0, M/2)` or `Kmax` outside `1..=M`.
pub fn dpss(
    m: usize,
    nw: f64,
    kmax: Option<usize>,
    sym: bool,
    norm: DpssNorm,
) -> Result<Vec<Vec<f64>>> {
    let k = kmax.unwrap_or(1);
    if m <= 1 {
        return Ok(vec![vec![1.0; m]]);
    }
    if k == 0 || k > m {
        return Err(window_error("Kmax must be greater than 0 and less than M"));
    }
    if nw >= m as f64 / 2.0 {
        return Err(window_error("NW must be less than M/2."));
    }
    if nw <= 0.0 {
        return Err(window_error("NW must be positive"));
    }
    let n = if sym { m } else { m + 1 };
    let w_band = nw / n as f64;
    let d: Vec<f64> = (0..n)
        .map(|i| ((n as f64 - 1.0 - 2.0 * i as f64) / 2.0).powi(2) * (2.0 * PI * w_band).cos())
        .collect();
    let e: Vec<f64> = (1..n).map(|i| i as f64 * (n - i) as f64 / 2.0).collect();
    let (_, vecs) = crate::linalg::eigh_tridiagonal(
        &NdArray::from_values(d),
        &NdArray::from_values(e),
        true,
        crate::linalg::Select::Index(n - k, n - 1),
        0.0,
    )?;
    let vecs = vecs.ok_or_else(|| window_error("no eigenvectors"))?;
    let v = vecs.to_vec(); // n x k, row-major
    // windows[j] is the eigenvector of the j-th largest eigenvalue
    let mut windows: Vec<Vec<f64>> = (0..k)
        .map(|j| (0..n).map(|i| v[i * k + (k - 1 - j)]).collect())
        .collect();
    for j in (0..k).step_by(2) {
        if windows[j].iter().sum::<f64>() < 0.0 {
            windows[j].iter_mut().for_each(|x| *x = -*x);
        }
    }
    let thresh = 1e-7f64.max(1.0 / n as f64);
    for j in (1..k).step_by(2) {
        if windows[j]
            .iter()
            .find(|x| **x * **x > thresh)
            .is_some_and(|x| *x < 0.0)
        {
            windows[j].iter_mut().for_each(|x| *x = -*x);
        }
    }
    if norm != DpssNorm::Two {
        let peak = windows
            .iter()
            .flatten()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        for w in &mut windows {
            w.iter_mut().for_each(|x| *x /= peak);
        }
        if n % 2 == 0 {
            let correction = if norm == DpssNorm::Approximate {
                (n * n) as f64 / ((n * n) as f64 + nw)
            } else {
                let s = fft::rfft(
                    &NdArray::from_values(windows[0].clone()),
                    None,
                    -1,
                    Norm::Backward,
                )?
                .to_vec();
                let mut total = s[0].re;
                for (i, z) in s.iter().enumerate().skip(1).take(n / 2) {
                    let shift = -(1.0 - 1.0 / n as f64) * i as f64;
                    let ang = -PI * shift;
                    // 2 * z * exp(-i pi shift), real part
                    total += 2.0 * (z.re * ang.cos() - z.im * ang.sin());
                }
                n as f64 / total
            };
            for w in &mut windows {
                w.iter_mut().for_each(|x| *x *= correction);
            }
        }
    }
    if !sym {
        for w in &mut windows {
            w.truncate(m);
        }
    }
    Ok(windows)
}
