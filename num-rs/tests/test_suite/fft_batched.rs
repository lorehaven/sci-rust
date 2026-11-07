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

#[test]
fn real_input_transforms_equal_those_of_the_same_numbers_as_complex() {
    use num_rs::fft::{fft2, fftn};
    let mut seed = 1234_u64;
    let to_complex = |v: &[f64], shape: &[usize]| {
        NdArray::from_vec(
            v.iter()
                .map(|&r| Complex { re: r, im: 0.0 })
                .collect::<Vec<C>>(),
            shape,
        )
        .expect("shape")
    };
    let same = |a: &NdArray<C>, b: &NdArray<C>, what: &str| {
        assert_eq!(a.shape(), b.shape(), "{what}");
        let scale = a.to_vec().len() as f64;
        for (k, (x, y)) in a.to_vec().iter().zip(b.to_vec()).enumerate() {
            assert!(close(*x, y, scale), "{what} at {k}: {x:?} vs {y:?}");
        }
    };
    // one dimension: even, odd, tiny, smooth and not
    for n in [
        1_usize, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 22, 26, 33, 64, 100, 202, 1000, 1024,
    ] {
        let v: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let (r, z) = (
            NdArray::from_vec(v.clone(), &[n]).expect("shape"),
            to_complex(&v, &[n]),
        );
        for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
            same(
                &fft(&r, None, -1, norm).expect("real"),
                &fft(&z, None, -1, norm).expect("complex"),
                &format!("fft n={n} {norm:?}"),
            );
        }
        // padded and cropped
        for m in [n + 2, n.saturating_sub(1).max(1), 2 * n] {
            same(
                &fft(&r, Some(m), -1, Norm::Backward).expect("real"),
                &fft(&z, Some(m), -1, Norm::Backward).expect("complex"),
                &format!("fft n={n} m={m}"),
            );
        }
    }
    // several dimensions and axes
    for shape in [
        vec![8_usize, 6],
        vec![5, 8],
        vec![4, 6, 10],
        vec![7, 4, 9, 6],
        vec![16, 16],
        vec![3, 5, 7],
    ] {
        let total: usize = shape.iter().product();
        let v: Vec<f64> = (0..total).map(|_| lcg(&mut seed)).collect();
        let (r, z) = (
            NdArray::from_vec(v.clone(), &shape).expect("shape"),
            to_complex(&v, &shape),
        );
        let nd = shape.len() as isize;
        for axis in -nd..nd {
            same(
                &fft(&r, None, axis, Norm::Backward).expect("real"),
                &fft(&z, None, axis, Norm::Backward).expect("complex"),
                &format!("fft {shape:?} axis {axis}"),
            );
        }
        if shape.len() >= 2 {
            same(
                &fft2(&r, None, None, Norm::Backward).expect("real"),
                &fft2(&z, None, None, Norm::Backward).expect("complex"),
                &format!("fft2 {shape:?}"),
            );
            same(
                &fft2(&r, Some(&[6, 8]), None, Norm::Ortho).expect("real"),
                &fft2(&z, Some(&[6, 8]), None, Norm::Ortho).expect("complex"),
                &format!("fft2 s {shape:?}"),
            );
        }
        same(
            &fftn(&r, None, None, Norm::Backward).expect("real"),
            &fftn(&z, None, None, Norm::Backward).expect("complex"),
            &format!("fftn {shape:?}"),
        );
        for axes in [vec![0_isize, -1], vec![-1, 0], vec![0], vec![nd - 1]] {
            same(
                &fftn(&r, None, Some(&axes), Norm::Backward).expect("real"),
                &fftn(&z, None, Some(&axes), Norm::Backward).expect("complex"),
                &format!("fftn {shape:?} axes {axes:?}"),
            );
        }
        if shape.len() == 3 {
            let axes = [2_isize, 0];
            same(
                &fftn(&r, Some(&[8, 6]), Some(&axes), Norm::Forward).expect("real"),
                &fftn(&z, Some(&[8, 6]), Some(&axes), Norm::Forward).expect("complex"),
                "fftn s axes",
            );
        }
    }
}

#[test]
fn large_real_input_transforms_over_two_axes_equal_the_complex_ones() {
    use num_rs::fft::{fft2, fftn};
    let mut seed = 99_u64;
    for shape in [
        vec![512_usize, 512],
        vec![600, 440],
        vec![2, 512, 256],
        vec![130, 2050],
    ] {
        let total: usize = shape.iter().product();
        let v: Vec<f64> = (0..total).map(|_| lcg(&mut seed)).collect();
        let r = NdArray::from_vec(v.clone(), &shape).expect("shape");
        let z = NdArray::from_vec(
            v.iter()
                .map(|&x| Complex { re: x, im: 0.0 })
                .collect::<Vec<C>>(),
            &shape,
        )
        .expect("shape");
        let same = |a: &NdArray<C>, b: &NdArray<C>, what: &str| {
            assert_eq!(a.shape(), b.shape(), "{what}");
            let scale = (shape[shape.len() - 1] * shape[shape.len() - 2]) as f64;
            for (k, (x, y)) in a.to_vec().iter().zip(b.to_vec()).enumerate() {
                assert!(close(*x, y, scale), "{what} at {k}: {x:?} vs {y:?}");
            }
        };
        same(
            &fft2(&r, None, None, Norm::Backward).expect("real"),
            &fft2(&z, None, None, Norm::Backward).expect("complex"),
            &format!("fft2 {shape:?}"),
        );
        let nd = shape.len() as isize;
        for axes in [vec![nd - 2, nd - 1], vec![nd - 1, nd - 2]] {
            same(
                &fftn(&r, None, Some(&axes), Norm::Ortho).expect("real"),
                &fftn(&z, None, Some(&axes), Norm::Ortho).expect("complex"),
                &format!("fftn {shape:?} axes {axes:?}"),
            );
        }
        same(
            &fft2(&r, Some(&[300, 512]), None, Norm::Forward).expect("real"),
            &fft2(&z, Some(&[300, 512]), None, Norm::Forward).expect("complex"),
            &format!("fft2 s {shape:?}"),
        );
    }
}

#[test]
fn lengths_with_a_large_prime_factor_equal_the_definition_and_repeat() {
    let mut seed = 555_u64;
    for n in [
        67_usize, 71, 97, 101, 134, 202, 303, 404, 917, 1009, 1011, 2018,
    ] {
        let data: Vec<C> = (0..n)
            .map(|_| Complex {
                re: lcg(&mut seed),
                im: lcg(&mut seed),
            })
            .collect();
        let scale = n as f64;
        let a = NdArray::from_vec(data.clone(), &[n]).expect("shape");
        // twice: the second time the plan of the length comes from the cache
        for round in 0..2 {
            for inverse in [false, true] {
                let want = dft(&data, inverse);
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
                        "n={n} inverse={inverse} round {round} at {k}"
                    );
                }
            }
        }
        // lanes along axis 0
        let lanes_n = 3;
        let all: Vec<C> = (0..n * lanes_n)
            .map(|_| Complex {
                re: lcg(&mut seed),
                im: lcg(&mut seed),
            })
            .collect();
        let b = NdArray::from_vec(all.clone(), &[n, lanes_n]).expect("shape");
        let got = fft(&b, None, 0, Norm::Backward)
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
        // a real signal of that length
        let real: Vec<f64> = data.iter().map(|z| z.re).collect();
        let r = NdArray::from_vec(real.clone(), &[n]).expect("shape");
        let want = dft(
            &real
                .iter()
                .map(|&x| Complex { re: x, im: 0.0 })
                .collect::<Vec<C>>(),
            false,
        );
        let got = fft(&r, None, -1, Norm::Backward)
            .expect("transform")
            .to_vec();
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(close(*g, *w, scale), "real n={n} at {k}");
        }
    }
}

#[test]
fn full_tiles_with_fused_first_and_last_passes_equal_the_definition() {
    let mut seed = 2718_u64;
    for n in [4_usize, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for (shape, axis) in [
            (vec![n, 16], 0_isize),
            (vec![16, n], 1),
            (vec![n, 11], 0),
            (vec![11, n], 1),
            (vec![3, n, 8], 1),
        ] {
            let total: usize = shape.iter().product();
            let data: Vec<C> = (0..total)
                .map(|_| Complex {
                    re: lcg(&mut seed),
                    im: lcg(&mut seed),
                })
                .collect();
            let a = NdArray::from_vec(data.clone(), &shape).expect("shape");
            let ax = axis as usize;
            let strides: Vec<usize> = (0..shape.len())
                .map(|d| shape[d + 1..].iter().product())
                .collect();
            for (inverse, norm) in [
                (false, Norm::Backward),
                (true, Norm::Forward),
                (false, Norm::Ortho),
                (true, Norm::Ortho),
            ] {
                let got = if inverse {
                    ifft(&a, None, axis, norm)
                } else {
                    fft(&a, None, axis, norm)
                }
                .expect("transform")
                .to_vec();
                let factor = if norm == Norm::Ortho {
                    1.0 / (n as f64).sqrt()
                } else {
                    1.0
                };
                for (idx, lane) in lanes(&data, &shape, ax) {
                    let want = dft(&lane, inverse);
                    for (k, w) in want.iter().enumerate() {
                        let w = Complex {
                            re: w.re * factor,
                            im: w.im * factor,
                        };
                        let g = got[idx[k]];
                        assert!(
                            close(g, w, n as f64),
                            "n={n} shape {shape:?} axis {axis} inverse={inverse} {norm:?} lane at {} k={k}: {g:?} vs {w:?}",
                            idx[0]
                        );
                    }
                }
            }
            let _ = strides;
        }
    }
}

#[test]
fn real_transforms_of_many_rows_equal_the_definition() {
    let mut seed = 31415_u64;
    for n in [
        4_usize, 6, 8, 10, 12, 16, 20, 24, 30, 32, 64, 100, 128, 200, 256, 512,
    ] {
        for rows in [8_usize, 19, 64] {
            let data: Vec<f64> = (0..rows * n).map(|_| lcg(&mut seed)).collect();
            let a = NdArray::from_vec(data.clone(), &[rows, n]).expect("shape");
            for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
                // rfft: the first n / 2 + 1 frequencies of every row
                let got = rfft(&a, None, -1, norm).expect("rfft").to_vec();
                let factor = match norm {
                    Norm::Backward => 1.0,
                    Norm::Ortho => 1.0 / (n as f64).sqrt(),
                    Norm::Forward => 1.0 / n as f64,
                };
                let h = n / 2 + 1;
                for r in 0..rows {
                    let lane: Vec<C> = data[r * n..(r + 1) * n]
                        .iter()
                        .map(|&x| Complex { re: x, im: 0.0 })
                        .collect();
                    let want = dft(&lane, false);
                    for k in 0..h {
                        let w = Complex {
                            re: want[k].re * factor,
                            im: want[k].im * factor,
                        };
                        assert!(
                            close(got[r * h + k], w, n as f64),
                            "rfft n={n} rows={rows} {norm:?} row {r} k={k}"
                        );
                    }
                }
                // irfft of an arbitrary half spectrum: the real part of the inverse transform of its Hermitian extension
                let spec: Vec<C> = (0..rows * h)
                    .map(|_| Complex {
                        re: lcg(&mut seed),
                        im: lcg(&mut seed),
                    })
                    .collect();
                let s = NdArray::from_vec(spec.clone(), &[rows, h]).expect("shape");
                let back = irfft(&s, Some(n), -1, norm).expect("irfft").to_vec();
                let inv_factor = match norm {
                    Norm::Backward => 1.0 / n as f64,
                    Norm::Ortho => 1.0 / (n as f64).sqrt(),
                    Norm::Forward => 1.0,
                };
                for r in 0..rows {
                    let mut full = vec![Complex { re: 0.0, im: 0.0 }; n];
                    for (k, slot) in full.iter_mut().enumerate() {
                        *slot = if k <= n / 2 {
                            spec[r * h + k]
                        } else {
                            let z = spec[r * h + n - k];
                            Complex {
                                re: z.re,
                                im: -z.im,
                            }
                        };
                    }
                    full[0].im = 0.0;
                    full[n / 2].im = 0.0;
                    let want = dft(&full, true);
                    for j in 0..n {
                        let (g, w) = (back[r * n + j], want[j].re * inv_factor);
                        assert!(
                            (g - w).abs() <= 1e-12 * n as f64,
                            "irfft n={n} rows={rows} {norm:?} row {r} j={j}: {g} vs {w}"
                        );
                    }
                }
            }
        }
    }
}
