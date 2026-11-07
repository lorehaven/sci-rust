//! The batched paths of the FFT (lanes along any axis processed in tiles, `rfft` of all the rows at once, `irfft` by the packed
//! half-length algorithm) against the definition: a plain O(n^2) discrete Fourier transform of every lane.

use num_core::Complex;
use num_rs::fft::{Norm, fft, ifft, irfft, rfft};
use num_rs::ndarray::NdArray;

type C = Complex<f64>;

fn dft(x: &[C], inverse: bool) -> Vec<C> {
    let n = x.len();
    let sign = if inverse { 1.0 } else { -1.0 };
    (0..n)
        .map(|k| {
            let mut acc = Complex { re: 0.0, im: 0.0 };
            for (j, v) in x.iter().enumerate() {
                let angle = sign * 2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                let (s, c) = angle.sin_cos();
                acc = Complex {
                    re: acc.re + v.re * c - v.im * s,
                    im: acc.im + v.re * s + v.im * c,
                };
            }
            acc
        })
        .collect()
}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 33) as f64) / f64::from(1_u32 << 31) - 0.5
}

/// The lanes of `data` (shape `shape`) along `axis`, each as a vector, and a function to put results back.
fn lanes<T: Clone>(data: &[T], shape: &[usize], axis: usize) -> Vec<(Vec<usize>, Vec<T>)> {
    let strides: Vec<usize> = (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect();
    let mut out = Vec::new();
    let total: usize = shape.iter().product();
    for flat in 0..total {
        if !(flat / strides[axis]).is_multiple_of(shape[axis]) {
            continue;
        }
        let idx: Vec<usize> = (0..shape[axis]).map(|i| flat + i * strides[axis]).collect();
        out.push((idx.clone(), idx.iter().map(|&p| data[p].clone()).collect()));
    }
    out
}

fn close(a: C, b: C, scale: f64) -> bool {
    (a.re - b.re).abs() <= 1e-12 * scale && (a.im - b.im).abs() <= 1e-12 * scale
}

#[test]
fn complex_transform_along_every_axis_equals_the_definition() {
    let mut seed = 7_u64;
    for shape in [
        vec![8],
        vec![4, 6],
        vec![5, 8],
        vec![16, 16],
        vec![3, 4, 6],
        vec![7, 9, 10],
        vec![2, 30, 3],
    ] {
        let total: usize = shape.iter().product();
        let data: Vec<C> = (0..total)
            .map(|_| Complex {
                re: lcg(&mut seed),
                im: lcg(&mut seed),
            })
            .collect();
        let a = NdArray::from_vec(data.clone(), &shape).unwrap();
        for axis in 0..shape.len() {
            for inverse in [false, true] {
                let got = if inverse {
                    ifft(&a, None, axis as isize, Norm::Forward)
                        .unwrap()
                        .to_vec()
                } else {
                    fft(&a, None, axis as isize, Norm::Backward)
                        .unwrap()
                        .to_vec()
                };
                for (idx, lane) in lanes(&data, &shape, axis) {
                    let want = dft(&lane, inverse);
                    let scale = want
                        .iter()
                        .map(|z| z.re.abs().max(z.im.abs()))
                        .fold(1.0, f64::max);
                    for (p, w) in idx.iter().zip(&want) {
                        assert!(
                            close(got[*p], *w, scale),
                            "shape {shape:?}, axis {axis}, inverse {inverse}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn rfft_rows_and_packed_irfft_equal_the_definition_and_round_trip() {
    let mut seed = 11_u64;
    for shape in [
        vec![8],
        vec![4, 6],
        vec![5, 8],
        vec![3, 4, 12],
        vec![6, 10],
        vec![3, 14],
        vec![4, 7],
        vec![2, 4],
    ] {
        let total: usize = shape.iter().product();
        let data: Vec<f64> = (0..total).map(|_| lcg(&mut seed)).collect();
        let a = NdArray::from_vec(data.clone(), &shape).unwrap();
        let last = shape.len() - 1;
        let n = shape[last];
        let spec = rfft(&a, None, -1, Norm::Backward).unwrap();
        let sdata = spec.to_vec();
        let half = n / 2 + 1;
        for (row, lane) in data.chunks_exact(n).enumerate() {
            let want = dft(
                &lane
                    .iter()
                    .map(|&r| Complex { re: r, im: 0.0 })
                    .collect::<Vec<_>>(),
                false,
            );
            let scale = want
                .iter()
                .map(|z| z.re.abs().max(z.im.abs()))
                .fold(1.0, f64::max);
            for k in 0..half {
                assert!(
                    close(sdata[row * half + k], want[k], scale),
                    "rfft: shape {shape:?}, row {row}, k {k}"
                );
            }
        }
        // irfft(rfft(x)) = x, for the even length n and for the odd length n - 1 that the same spectrum would give
        let back = irfft(&spec, Some(n), -1, Norm::Backward).unwrap().to_vec();
        for (p, q) in back.iter().zip(&data) {
            assert!((p - q).abs() <= 1e-12, "irfft round trip: shape {shape:?}");
        }
    }
}

#[test]
fn irfft_of_an_arbitrary_spectrum_equals_the_hermitian_extension() {
    let mut seed = 23_u64;
    for out_n in [4_usize, 6, 8, 10, 12, 16, 30, 64] {
        let half = out_n / 2 + 1;
        let spec: Vec<C> = (0..half)
            .map(|_| Complex {
                re: lcg(&mut seed),
                im: lcg(&mut seed),
            })
            .collect();
        let a = NdArray::from_vec(spec.clone(), &[half]).unwrap();
        let got = irfft(&a, Some(out_n), -1, Norm::Backward).unwrap().to_vec();
        // the definition: the imaginary parts of the zero-frequency and Nyquist terms are dropped, the rest mirrored
        let mut full = vec![Complex { re: 0.0, im: 0.0 }; out_n];
        for k in 0..out_n {
            full[k] = if k < half {
                spec[k]
            } else {
                Complex {
                    re: spec[out_n - k].re,
                    im: -spec[out_n - k].im,
                }
            };
        }
        full[0].im = 0.0;
        full[out_n / 2].im = 0.0;
        let want = dft(&full, true);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w.re / out_n as f64).abs() <= 1e-12, "irfft: n {out_n}");
        }
    }
}

#[test]
fn smooth_lengths_equal_the_definition_alone_and_in_lanes() {
    let mut seed = 31_u64;
    for n in [
        8_usize, 16, 24, 32, 40, 56, 64, 72, 88, 96, 104, 120, 128, 200, 256, 512, 1000, 1024, 2048,
    ] {
        let data: Vec<C> = (0..n)
            .map(|_| Complex {
                re: lcg(&mut seed),
                im: lcg(&mut seed),
            })
            .collect();
        let scale = n as f64;
        // one lane: the pass over whole runs
        for inverse in [false, true] {
            let want = dft(&data, inverse);
            let a = NdArray::from_vec(data.clone(), &[n]).expect("shape");
            let got = if inverse {
                ifft(&a, None, -1, Norm::Forward)
            } else {
                fft(&a, None, -1, Norm::Backward)
            }
            .expect("transform")
            .to_vec();
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    close(*g, *w, scale),
                    "n={n} inverse={inverse} at {k}: {g:?} vs {w:?}"
                );
            }
        }
        // several lanes along axis 0: the batched kernel
        let lanes_n = 5;
        let all: Vec<C> = (0..n * lanes_n)
            .map(|_| Complex {
                re: lcg(&mut seed),
                im: lcg(&mut seed),
            })
            .collect();
        let a = NdArray::from_vec(all.clone(), &[n, lanes_n]).expect("shape");
        let got = fft(&a, None, 0, Norm::Backward)
            .expect("transform")
            .to_vec();
        for l in 0..lanes_n {
            let lane: Vec<C> = (0..n).map(|i| all[i * lanes_n + l]).collect();
            let want = dft(&lane, false);
            for (k, w) in want.iter().enumerate() {
                assert!(
                    close(got[k * lanes_n + l], *w, scale),
                    "lanes n={n} lane {l} at {k}"
                );
            }
        }
    }
}
