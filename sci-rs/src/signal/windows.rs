//! `scipy.signal.windows`: window functions, and `get_window`.

use std::f64::consts::PI;

use crate::Result;
use crate::special as sp;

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
    })
}
