//! `scipy.fftpack.convolve`: convolution with a periodic kernel given by its Fourier coefficients in FFTPACK's packed layout.

use crate::{ErrorKind, NumError, Result};

/// `init_convolution_kernel(n, kernel_func, d=0, zero_nyquist=None)`: the packed Fourier coefficients
/// `[w(0), Re w(1), Im w(1), ..., w(n/2)]` (each divided by `n`) of the `d`-th derivative of the periodic kernel whose
/// symbol is `kernel_func(k)`. `zero_nyquist` defaults to `d % 2`.
#[must_use]
pub fn init_convolution_kernel(
    n: usize,
    kernel_func: impl Fn(i64) -> f64,
    d: u32,
    zero_nyquist: Option<bool>,
) -> Vec<f64> {
    let zero_nyquist = zero_nyquist.unwrap_or(d % 2 == 1);
    let nf = n as f64;
    let mut omega = vec![0.0; n];
    omega[0] = kernel_func(0) / nf;
    let (sign_re, sign_im) = match d % 4 {
        0 => (1.0, 1.0),
        1 => (1.0, -1.0),
        2 => (-1.0, -1.0),
        _ => (-1.0, 1.0),
    };
    // d % 4: 0 -> (+, +), 1 -> (+, -), 2 -> (-, -), 3 -> (-, +)
    for k in 1..=(n.saturating_sub(1)) / 2 {
        let v = kernel_func(k as i64) / nf;
        omega[2 * k - 1] = sign_re * v;
        omega[2 * k] = sign_im * v;
    }
    if n.is_multiple_of(2) && n >= 2 {
        omega[n - 1] = if zero_nyquist {
            0.0
        } else {
            sign_re * kernel_func((n / 2) as i64) / nf
        };
    }
    omega
}

/// `convolve(x, omega, swap_real_imag=0)`: the packed real FFT of `x` multiplied element by element by `omega` (or, with
/// `swap_real_imag`, with the real and imaginary slots of `x` crossed) and transformed back without the `1/n` factor.
///
/// # Errors
/// `ValueError` if `omega` and `x` differ in length or are empty.
pub fn convolve(x: &[f64], omega: &[f64], swap_real_imag: bool) -> Result<Vec<f64>> {
    let n = x.len();
    if n == 0 || omega.len() != n {
        return Err(NumError::new(
            ErrorKind::Value,
            "`omega` must have the length of `x`".to_string(),
        ));
    }
    let p = super::rfft(x)?;
    let mut q = vec![0.0; n];
    q[0] = p[0] * omega[0];
    if n.is_multiple_of(2) {
        q[n - 1] = p[n - 1] * omega[n - 1];
    }
    for k in 1..=(n - 1) / 2 {
        if swap_real_imag {
            q[2 * k - 1] = p[2 * k] * omega[2 * k];
            q[2 * k] = p[2 * k - 1] * omega[2 * k - 1];
        } else {
            q[2 * k - 1] = p[2 * k - 1] * omega[2 * k - 1];
            q[2 * k] = p[2 * k] * omega[2 * k];
        }
    }
    Ok(super::irfft(&q)?
        .into_iter()
        .map(|v| v * n as f64)
        .collect())
}

/// `convolve_z(x, omega_real, omega_imag)`: the packed real FFT of `x` multiplied by the complex symbol
/// `omega_real[k] + i omega_imag[k]` of each pair of slots and transformed back without the `1/n` factor.
///
/// SciPy's Fortran applies, to the pair `(p[2k-1], p[2k])`, the matrix `[[re[2k-1], im[2k]], [im[2k-1], re[2k]]]`
/// and, to the zero and Nyquist slots, the sum `re + im`; this is reproduced slot for slot.
///
/// # Errors
/// `ValueError` if the three arrays differ in length or are empty.
pub fn convolve_z(x: &[f64], omega_real: &[f64], omega_imag: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    if n == 0 || omega_real.len() != n || omega_imag.len() != n {
        return Err(NumError::new(
            ErrorKind::Value,
            "`omega_real` and `omega_imag` must have the length of `x`".to_string(),
        ));
    }
    let p = super::rfft(x)?;
    let mut q = vec![0.0; n];
    q[0] = p[0] * (omega_real[0] + omega_imag[0]);
    if n.is_multiple_of(2) && n > 1 {
        q[n - 1] = p[n - 1] * (omega_real[n - 1] + omega_imag[n - 1]);
    }
    for k in 1..=(n - 1) / 2 {
        let (a, b) = (2 * k - 1, 2 * k);
        q[a] = omega_real[a] * p[a] + omega_imag[b] * p[b];
        q[b] = omega_imag[a] * p[a] + omega_real[b] * p[b];
    }
    Ok(super::irfft(&q)?
        .into_iter()
        .map(|v| v * n as f64)
        .collect())
}
