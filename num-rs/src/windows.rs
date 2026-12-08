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
            let mut norm = [0.0_f64];
            crate::math::i0_block(&[beta], &mut norm);
            let mut out = vec![0.0_f64; m];
            // the values are independent, so long windows are split among threads
            crate::parallel::fill_parallel(&mut out, 4096, |start, part| {
                let mut args = [0.0_f64; 256];
                for (b, block) in part.chunks_mut(256).enumerate() {
                    let at = start + b * 256;
                    for (j, a) in args[..block.len()].iter_mut().enumerate() {
                        let r = ((at + j) as f64 - alpha) / alpha;
                        *a = beta * (1.0 - r * r).sqrt();
                    }
                    crate::math::i0_block(&args[..block.len()], block);
                    for v in block.iter_mut() {
                        *v /= norm[0];
                    }
                }
            });
            NdArray::from_values(out)
        }
    }
}

#[cfg(test)]
mod kaiser_tests {
    use super::*;

    /// The window as it was first written, one series at a time.
    fn reference(m: usize, beta: f64) -> Vec<f64> {
        match m {
            0 => vec![],
            1 => vec![1.0],
            _ => {
                let alpha = (m as f64 - 1.0) / 2.0;
                let bessel = |x: f64| crate::i0(&NdArray::from_values(vec![x])).to_vec()[0];
                let norm = bessel(beta);
                (0..m)
                    .map(|k| {
                        let r = (k as f64 - alpha) / alpha;
                        bessel(beta * (1.0 - r * r).sqrt()) / norm
                    })
                    .collect()
            }
        }
    }

    #[test]
    fn kaiser_is_the_series_to_the_bit() {
        for m in [0, 1, 2, 3, 255, 256, 257, 5000, 20_000] {
            for beta in [0.0, 0.5, 5.0, 14.0, 35.0] {
                let got = kaiser(m, beta).to_vec();
                let want = reference(m, beta);
                assert_eq!(got.len(), want.len());
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(g, w)| g.to_bits() == w.to_bits()),
                    "m {m} beta {beta}"
                );
            }
        }
        assert!(kaiser(10, f64::NAN).to_vec().iter().all(|v| v.is_nan()));
    }
}
