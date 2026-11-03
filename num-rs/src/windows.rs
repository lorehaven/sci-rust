//! Window functions: `bartlett`, `blackman`, `hamming`, `hanning`, `kaiser`.

use std::f64::consts::PI;

use crate::ndarray::NdArray;

/// The points `1 - m, 3 - m, ..., m - 1` the cosine windows are written over.
fn symmetric_points(m: usize) -> Vec<f64> {
    (0..m).map(|k| (1.0 - m as f64) + 2.0 * k as f64).collect()
}

fn cosine_window(m: usize, f: impl Fn(f64) -> f64) -> NdArray<f64> {
    match m {
        0 => NdArray::from_values(Vec::new()),
        1 => NdArray::from_values(vec![1.0]),
        _ => NdArray::from_values(
            symmetric_points(m)
                .into_iter()
                .map(|n| f(n / (m as f64 - 1.0)))
                .collect(),
        ),
    }
}

/// `numpy.bartlett(M)`: the triangular window.
#[must_use]
pub fn bartlett(m: usize) -> NdArray<f64> {
    cosine_window(m, |x| if x <= 0.0 { 1.0 + x } else { 1.0 - x })
}

/// `numpy.blackman(M)`.
#[must_use]
pub fn blackman(m: usize) -> NdArray<f64> {
    cosine_window(m, |x| {
        0.42 + 0.5 * (PI * x).cos() + 0.08 * (2.0 * PI * x).cos()
    })
}

/// `numpy.hamming(M)`.
#[must_use]
pub fn hamming(m: usize) -> NdArray<f64> {
    cosine_window(m, |x| 0.54 + 0.46 * (PI * x).cos())
}

/// `numpy.hanning(M)`.
#[must_use]
pub fn hanning(m: usize) -> NdArray<f64> {
    cosine_window(m, |x| 0.5 + 0.5 * (PI * x).cos())
}

/// `numpy.kaiser(M, beta)`: the Kaiser window.
#[must_use]
pub fn kaiser(m: usize, beta: f64) -> NdArray<f64> {
    match m {
        0 => NdArray::from_values(Vec::new()),
        1 => NdArray::from_values(vec![1.0]),
        _ => {
            let alpha = (m as f64 - 1.0) / 2.0;
            let bessel = |x: f64| crate::i0(&NdArray::from_values(vec![x])).to_vec()[0];
            let norm = bessel(beta);
            NdArray::from_values(
                (0..m)
                    .map(|k| {
                        let r = (k as f64 - alpha) / alpha;
                        bessel(beta * (1.0 - r * r).sqrt()) / norm
                    })
                    .collect(),
            )
        }
    }
}
