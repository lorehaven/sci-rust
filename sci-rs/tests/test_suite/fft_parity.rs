//! `sci_rs::fft` against `scipy.fft`: the cosine and sine transforms of every type and norm, and the length helpers.

use num_rs::fft::Norm;
use num_rs::ndarray::NdArray;
use sci_rs::fft;

use super::golden::{Case, arr, check_by, rep};

type Transform = fn(&NdArray<f64>, usize, isize, Norm) -> sci_rs::Result<NdArray<f64>>;
type TransformN = fn(&NdArray<f64>, usize, Option<&[isize]>, Norm) -> sci_rs::Result<NdArray<f64>>;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn lanes() -> Vec<Vec<f64>> {
    vec![
        vec![0.3, -1.2, 2.5, 0.0, 1.1, -0.7, 3.3, 0.9],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        vec![0.3, -1.2, 2.5, 0.0, 1.1],
        vec![1.0, 0.5, -0.25, 2.0, 4.0],
        vec![2.0, -3.0],
    ]
}

fn grid() -> NdArray<f64> {
    NdArray::from_vec((0..12).map(|i| f64::from(i * i)).collect(), &[3, 4]).expect("shape")
}

fn hx(n: usize) -> NdArray<num_core::Complex<f64>> {
    let v: Vec<num_core::Complex<f64>> = (0..n)
        .map(|k| num_core::Complex {
            re: (k * 7 % 5) as f64 - 2.0,
            im: (k * 3 % 4) as f64 - 1.5,
        })
        .collect();
    NdArray::from_values(v)
}

fn cx(a: sci_rs::Result<NdArray<num_core::Complex<f64>>>) -> String {
    a.map_or_else(
        |e| e.kind().name().to_string(),
        |z| format!("[{}, {}]", rep(&z.map(|c| c.re)), rep(&z.map(|c| c.im))),
    )
}

fn hermitian_cases(cases: &mut Vec<Case>) {
    for (label, norm) in [
        ("backward", Norm::Backward),
        ("ortho", Norm::Ortho),
        ("forward", Norm::Forward),
    ] {
        cases.push(case(format!("ft.hfft_nd_{label}"), move || {
            let x = hx(12).reshape(&[3, 4]).unwrap();
            let y = hx(24).reshape(&[2, 3, 4]).unwrap();
            let parts = [
                arr(fft::hfft2(&x, None, None, norm)),
                arr(fft::hfft2(&x, Some(&[4, 6]), None, norm)),
                arr(fft::hfftn(&y, None, None, norm)),
                arr(fft::hfftn(&y, None, Some(&[0, 2]), norm)),
                arr(fft::hfftn(&y, Some(&[3, 5]), Some(&[1, 2]), norm)),
                arr(fft::hfft2(&x, None, Some(&[0, 1]), norm)),
            ];
            format!("[{}]", parts.join(", "))
        }));
        cases.push(case(format!("ft.ihfft_nd_{label}"), move || {
            let r = |n: usize, f: &dyn Fn(usize) -> f64| {
                NdArray::from_values((0..n).map(f).collect::<Vec<f64>>())
            };
            let x = r(12, &|k| ((k * k) % 7) as f64 - 3.0)
                .reshape(&[3, 4])
                .unwrap();
            let y = r(24, &|k| ((k * 5) % 11) as f64 - 5.0)
                .reshape(&[2, 3, 4])
                .unwrap();
            let parts = [
                cx(fft::ihfft2(&x, None, None, norm)),
                cx(fft::ihfft2(&x, Some(&[4, 6]), None, norm)),
                cx(fft::ihfftn(&y, None, None, norm)),
                cx(fft::ihfftn(&y, None, Some(&[0, 2]), norm)),
                cx(fft::ihfftn(&y, Some(&[3, 5]), Some(&[1, 2]), norm)),
            ];
            format!("[{}]", parts.join(", "))
        }));
    }
}

fn fht_cases(cases: &mut Vec<Case>) {
    cases.push(case("ft.fht", || {
        let r: Vec<f64> = (0..32)
            .map(|i| 10.0_f64.powf(-3.0 + 4.0 * f64::from(i) / 31.0))
            .collect();
        let d = (r[1] / r[0]).ln();
        let a: Vec<f64> = r
            .iter()
            .map(|x| x.powf(1.5) * (-x * x / 2.0).exp())
            .collect();
        let a2: Vec<f64> = r
            .iter()
            .map(|x| (3.0 * x).sin() * (-x).exp() + 0.1 * x)
            .collect();
        let off = [
            fft::fhtoffset(d, 0.0, 0.0, 0.0),
            fft::fhtoffset(d, 0.5, -2.0, 0.3),
            fft::fhtoffset(d, 1.5, 1.0, -0.2),
            fft::fhtoffset(d, -0.5, 0.0, 0.0),
        ];
        let round = fft::fht(&a, d, 0.7, 0.4, 0.2).unwrap();
        let outs = [
            fft::fht(&a, d, 0.0, 0.0, 0.0).unwrap(),
            fft::fht(&a, d, 0.5, off[1], 0.3).unwrap(),
            fft::fht(&a2, d, 1.5, 0.2, 0.0).unwrap(),
            fft::fht(&a2[..31], d, 1.0, -0.3, 0.5).unwrap(),
            fft::ifht(&a, d, 0.0, 0.0, 0.0).unwrap(),
            fft::ifht(&a2, d, 1.5, 0.2, -0.1).unwrap(),
            fft::ifht(&round, d, 0.7, 0.4, 0.2).unwrap(),
        ];
        let fmt = |v: &[f64]| rep(&NdArray::from_values(v.to_vec()));
        format!(
            "[[{}], {}]",
            outs.iter().map(|o| fmt(o)).collect::<Vec<_>>().join(", "),
            fmt(&off)
        )
    }));
}

/// `_ftr(n)` of the generator: `((7 k) % 11 - 5) / 4`.
fn rr(n: usize) -> NdArray<f64> {
    NdArray::from_values(
        (0..n)
            .map(|k| ((k * 7) % 11) as f64 / 4.0 - 5.0 / 4.0)
            .collect::<Vec<f64>>(),
    )
}

/// `_ftz(n)` of the generator: `_ftr(n)` plus `i ((5 k) % 9 - 4) / 2`.
fn zz(n: usize) -> NdArray<num_core::Complex<f64>> {
    NdArray::from_values(
        (0..n)
            .map(|k| num_core::Complex {
                re: ((k * 7) % 11) as f64 / 4.0 - 5.0 / 4.0,
                im: ((k * 5) % 9) as f64 / 2.0 - 2.0,
            })
            .collect::<Vec<_>>(),
    )
}

fn shaped<T: Clone>(a: NdArray<T>, shape: &[usize]) -> NdArray<T> {
    let shape: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
    a.reshape(&shape).expect("reshape")
}

fn group(parts: &[String]) -> String {
    format!("[{}]", parts.join(", "))
}

/// The cases that call `scipy.fft` and `scipy.fftpack` by name: every transform with `n`, `s`, `axes` and `norm`.
fn named_cases(cases: &mut Vec<Case>) {
    for (label, norm) in [
        ("backward", Norm::Backward),
        ("ortho", Norm::Ortho),
        ("forward", Norm::Forward),
    ] {
        cases.push(case(format!("ft.n_fft_1d_{label}"), move || {
            group(&[
                cx(fft::fft(&zz(8), None, -1, norm)),
                cx(fft::fft(&zz(7), Some(5), -1, norm)),
                cx(fft::fft(&rr(6), Some(10), -1, norm)),
                cx(fft::ifft(&zz(9), None, -1, norm)),
                cx(fft::ifft(&zz(6), Some(8), -1, norm)),
                cx(fft::ifft(&rr(5), None, -1, norm)),
                cx(fft::fft(&shaped(zz(12), &[3, 4]), None, 0, norm)),
                cx(fft::fft(&shaped(rr(12), &[3, 4]), Some(6), -1, norm)),
                cx(fft::ifft(&shaped(zz(12), &[3, 4]), None, 0, norm)),
                cx(fft::fft(&zz(1), None, -1, norm)),
            ])
        }));
        cases.push(case(format!("ft.n_rfft_1d_{label}"), move || {
            let roundtrip =
                fft::rfft(&rr(8), None, -1, norm).and_then(|s| fft::irfft(&s, None, -1, norm));
            group(&[
                cx(fft::rfft(&rr(8), None, -1, norm)),
                cx(fft::rfft(&rr(7), Some(4), -1, norm)),
                cx(fft::rfft(&rr(5), Some(9), -1, norm)),
                cx(fft::rfft(&shaped(rr(12), &[3, 4]), None, 0, norm)),
                arr(roundtrip),
                arr(fft::irfft(&zz(5), None, -1, norm)),
                arr(fft::irfft(&zz(5), Some(7), -1, norm)),
                arr(fft::irfft(&zz(6), Some(4), -1, norm)),
                arr(fft::irfft(&shaped(zz(12), &[3, 4]), None, 0, norm)),
                arr(fft::irfft(&shaped(zz(12), &[3, 4]), Some(5), -1, norm)),
            ])
        }));
        cases.push(case(format!("ft.n_hfft_1d_{label}"), move || {
            group(&[
                arr(fft::hfft(&zz(5), None, -1, norm)),
                arr(fft::hfft(&zz(5), Some(7), -1, norm)),
                arr(fft::hfft(&zz(6), Some(4), -1, norm)),
                cx(fft::ihfft(&rr(8), None, -1, norm)),
                cx(fft::ihfft(&rr(7), Some(5), -1, norm)),
                cx(fft::ihfft(&shaped(rr(12), &[3, 4]), None, 0, norm)),
                arr(fft::hfft(&shaped(zz(12), &[3, 4]), None, 0, norm)),
            ])
        }));
        cases.push(case(format!("ft.n_fftn_{label}"), move || {
            let x = shaped(zz(24), &[2, 3, 4]);
            let xr = shaped(rr(24), &[2, 3, 4]);
            group(&[
                cx(fft::fft2(&x, None, None, norm)),
                cx(fft::fft2(&x, Some(&[2, 5]), None, norm)),
                cx(fft::fft2(&x, None, Some(&[0, 2]), norm)),
                cx(fft::fftn(&x, None, None, norm)),
                cx(fft::fftn(&x, Some(&[3, 3, 5]), None, norm)),
                cx(fft::fftn(&x, None, Some(&[0, 1]), norm)),
                cx(fft::ifft2(&x, None, None, norm)),
                cx(fft::ifftn(&x, Some(&[2, 2]), Some(&[1, 2]), norm)),
                cx(fft::ifftn(&x, None, None, norm)),
                cx(fft::fft2(&xr, None, None, norm)),
                cx(fft::fftn(&xr, None, None, norm)),
                cx(fft::ifft2(&xr, Some(&[4, 3]), None, norm)),
            ])
        }));
        cases.push(case(format!("ft.n_rfftn_{label}"), move || {
            let x = shaped(zz(24), &[2, 3, 4]);
            let xr = shaped(rr(24), &[2, 3, 4]);
            let roundtrip = fft::rfftn(&xr, None, None, norm)
                .and_then(|s| fft::irfftn(&s, Some(&[2, 3, 4]), None, norm));
            group(&[
                cx(fft::rfft2(&xr, None, None, norm)),
                cx(fft::rfft2(&xr, Some(&[2, 5]), None, norm)),
                cx(fft::rfftn(&xr, None, None, norm)),
                cx(fft::rfftn(&xr, None, Some(&[0, 2]), norm)),
                cx(fft::rfftn(&xr, Some(&[3, 3, 6]), None, norm)),
                arr(fft::irfft2(&x, None, None, norm)),
                arr(fft::irfft2(&x, Some(&[3, 6]), None, norm)),
                arr(fft::irfftn(&x, None, None, norm)),
                arr(fft::irfftn(&x, Some(&[2, 3, 5]), None, norm)),
                arr(fft::irfftn(&x, None, Some(&[0, 1]), norm)),
                arr(roundtrip),
            ])
        }));
    }
    cases.push(case("ft.n_freq_shift", || {
        let ns = [1usize, 2, 3, 4, 7, 8, 9, 10];
        let freqs = |f: fn(usize, f64) -> sci_rs::Result<NdArray<f64>>| {
            group(
                &ns.iter()
                    .flat_map(|&n| [1.0, 0.25].map(|d| arr(f(n, d))))
                    .collect::<Vec<_>>(),
            )
        };
        let small = [1usize, 2, 3, 6, 7];
        let axes: [Option<&[isize]>; 5] =
            [None, Some(&[0]), Some(&[1]), Some(&[0, 1]), Some(&[-1])];
        let g = || shaped(rr(20), &[4, 5]);
        group(&[
            freqs(fft::fftfreq),
            freqs(fft::rfftfreq),
            group(&small.map(|n| arr(fft::fftshift(&rr(n), None)))),
            group(&small.map(|n| arr(fft::ifftshift(&rr(n), None)))),
            group(&axes.map(|a| arr(fft::fftshift(&g(), a)))),
            group(&axes.map(|a| arr(fft::ifftshift(&g(), a)))),
            cx(fft::fftshift(&zz(7), None)),
            cx(fft::ifftshift(&zz(6), None)),
        ])
    }));
    cases.push(case("ft.n_freq_bad", || arr(fft::fftfreq(0, 1.0))));
    cases.push(case("ft.n_rfreq_bad", || arr(fft::rfftfreq(0, 1.0))));
    cases.push(case("ft.n_fft_empty", || {
        cx(fft::fft(&rr(0), None, -1, Norm::Backward))
    }));
    cases.push(case("ft.n_fft_bad_axis", || {
        cx(fft::fft(&rr(4), None, 1, Norm::Backward))
    }));
    cases.push(case("ft.n_fft_bad_n", || {
        cx(fft::fft(&rr(4), Some(0), -1, Norm::Backward))
    }));
    fftpack_named_cases(cases);
}

fn fftpack_named_cases(cases: &mut Vec<Case>) {
    use sci_rs::fftpack as fp;
    let b = Norm::Backward;
    cases.push(case("ft.p_fft", move || {
        let x = shaped(zz(12), &[3, 4]);
        let x3 = shaped(zz(24), &[2, 3, 4]);
        let xr = shaped(rr(24), &[2, 3, 4]);
        group(&[
            cx(fp::fft(&zz(8), None, -1, b)),
            cx(fp::fft(&rr(7), Some(5), -1, b)),
            cx(fp::fft(&zz(6), Some(9), -1, b)),
            cx(fp::ifft(&zz(6), Some(8), -1, b)),
            cx(fp::ifft(&rr(9), None, -1, b)),
            cx(fp::fft(&x, None, 0, b)),
            cx(fp::ifft(&x, None, 0, b)),
            cx(fp::fft2(&x3, None, None, b)),
            cx(fp::fft2(&x3, Some(&[2, 5]), None, b)),
            cx(fp::fft2(&x3, None, Some(&[0, 2]), b)),
            cx(fp::ifft2(&x3, None, None, b)),
            cx(fp::ifft2(&xr, Some(&[4, 3]), None, b)),
            cx(fp::fftn(&x3, None, None, b)),
            cx(fp::fftn(&x3, Some(&[3, 3, 5]), None, b)),
            cx(fp::fftn(&x3, None, Some(&[0, 1]), b)),
            cx(fp::ifftn(&x3, None, None, b)),
            cx(fp::ifftn(&x3, Some(&[2, 2]), Some(&[1, 2]), b)),
            cx(fp::fftn(&xr, None, None, b)),
        ])
    }));
    cases.push(case("ft.p_freq_shift", || {
        let ns = [1usize, 2, 3, 4, 7, 8, 9];
        let freqs = |f: fn(usize, f64) -> sci_rs::Result<NdArray<f64>>| {
            group(
                &ns.iter()
                    .flat_map(|&n| [1.0, 0.25].map(|d| arr(f(n, d))))
                    .collect::<Vec<_>>(),
            )
        };
        let small = [1usize, 2, 3, 6, 7];
        let axes: [Option<&[isize]>; 4] = [None, Some(&[0]), Some(&[1]), Some(&[0, 1])];
        let g = || shaped(rr(20), &[4, 5]);
        group(&[
            freqs(fp::fftfreq),
            freqs(fp::rfftfreq),
            group(&small.map(|n| arr(fp::fftshift(&rr(n), None)))),
            group(&small.map(|n| arr(fp::ifftshift(&rr(n), None)))),
            group(&axes.map(|a| arr(fp::fftshift(&g(), a)))),
            group(&axes.map(|a| arr(fp::ifftshift(&g(), a)))),
            group(
                &[0usize, 1, 2, 7, 11, 13, 17, 31, 97, 127, 331, 1021, 4001]
                    .map(|n| fp::next_fast_len(n).to_string()),
            ),
        ])
    }));
    for (label, ortho) in [("None", false), ("ortho", true)] {
        let types: Vec<usize> = if ortho {
            vec![2, 3, 4]
        } else {
            vec![1, 2, 3, 4]
        };
        let norm = if ortho { Norm::Ortho } else { Norm::Backward };
        let t1 = types.clone();
        cases.push(case(format!("ft.p_dct_{label}"), move || {
            let g = NdArray::from_vec((0..12).map(|i| f64::from(i * i) - 5.0).collect(), &[3, 4])
                .expect("shape");
            group(
                &t1.iter()
                    .map(|&t| {
                        group(&[
                            arr(fp::dct(&rr(8), t, -1, norm)),
                            arr(fp::dct(&rr(7), t, -1, norm)),
                            arr(fp::dct(&g, t, 0, norm)),
                            arr(fp::idct(&rr(8), t, -1, norm)),
                            arr(fp::idct(&g, t, -1, norm)),
                            arr(fp::dst(&rr(8), t, -1, norm)),
                            arr(fp::dst(&rr(5), t, -1, norm)),
                            arr(fp::dst(&g, t, 0, norm)),
                            arr(fp::idst(&rr(8), t, -1, norm)),
                            arr(fp::idst(&g, t, -1, norm)),
                        ])
                    })
                    .collect::<Vec<_>>(),
            )
        }));
        cases.push(case(format!("ft.p_dctn_{label}"), move || {
            let g = NdArray::from_vec((0..12).map(|i| f64::from(i * i) - 5.0).collect(), &[3, 4])
                .expect("shape");
            let h = shaped(rr(24), &[2, 3, 4]);
            group(
                &types
                    .iter()
                    .map(|&t| {
                        group(&[
                            arr(fp::dctn(&g, t, None, norm)),
                            arr(fp::dctn(&h, t, Some(&[0, 2]), norm)),
                            arr(fp::idctn(&g, t, None, norm)),
                            arr(fp::idctn(&h, t, None, norm)),
                            arr(fp::dstn(&g, t, None, norm)),
                            arr(fp::dstn(&h, t, Some(&[1, 2]), norm)),
                            arr(fp::idstn(&g, t, None, norm)),
                            arr(fp::idstn(&h, t, None, norm)),
                        ])
                    })
                    .collect::<Vec<_>>(),
            )
        }));
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    hermitian_cases(&mut cases);
    fht_cases(&mut cases);
    named_cases(&mut cases);
    let transforms: [(&str, Transform); 4] = [
        ("dct", fft::dct),
        ("dst", fft::dst),
        ("idct", fft::idct),
        ("idst", fft::idst),
    ];
    let norms = [
        ("None", Norm::Backward),
        ("ortho", Norm::Ortho),
        ("forward", Norm::Forward),
    ];
    for (name, f) in transforms {
        for ty in 1..=4 {
            for (label, norm) in norms {
                cases.push(case(format!("ft.{name}_{ty}_{label}"), move || {
                    let rows: Vec<String> = lanes()
                        .into_iter()
                        .map(|l| {
                            let x = NdArray::from_values(l);
                            f(&x, ty, -1, norm)
                                .map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
                        })
                        .collect();
                    format!("[{}]", rows.join(", "))
                }));
            }
        }
    }
    let on_grid = |name: &'static str, f: Transform, ty: usize, axis: isize, norm: Norm| {
        case(format!("ft.{name}"), move || {
            arr(f(&grid(), ty, axis, norm))
        })
    };
    cases.push(on_grid("dct_axis0", fft::dct, 2, 0, Norm::Backward));
    cases.push(on_grid("dst_axis_last", fft::dst, 3, -1, Norm::Ortho));
    let on_all = |name: &'static str, f: TransformN, ty: usize, norm: Norm| {
        case(format!("ft.{name}"), move || {
            arr(f(&grid(), ty, None, norm))
        })
    };
    cases.push(on_all("dctn", fft::dctn, 2, Norm::Backward));
    cases.push(on_all("idctn", fft::idctn, 2, Norm::Ortho));
    cases.push(on_all("dstn", fft::dstn, 1, Norm::Backward));
    cases.push(on_all("idstn", fft::idstn, 4, Norm::Ortho));
    cases.push(case("ft.dct_bad_type", || {
        let x = NdArray::from_values(vec![0.0, 1.0, 2.0, 3.0]);
        arr(fft::dct(&x, 5, -1, Norm::Backward))
    }));
    cases.push(case("ft.dct1_single", || {
        let x = NdArray::from_values(vec![1.0]);
        arr(fft::dct(&x, 1, -1, Norm::Backward))
    }));
    let targets = [1, 2, 7, 11, 13, 17, 97, 127, 1021, 10007, 100_003];
    cases.push(case("ft.next_fast_len", move || {
        let rows: Vec<String> = targets
            .iter()
            .map(|&n| {
                format!(
                    "[{}, {}]",
                    fft::next_fast_len(n, true),
                    fft::next_fast_len(n, false)
                )
            })
            .collect();
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("ft.prev_fast_len", move || {
        let rows: Vec<String> = targets
            .iter()
            .map(|&n| {
                format!(
                    "[{}, {}]",
                    fft::prev_fast_len(n, true),
                    fft::prev_fast_len(n, false)
                )
            })
            .collect();
        format!("[{}]", rows.join(", "))
    }));
    fftpack_cases(&mut cases);
    cases
}

fn fftpack_cases(cases: &mut Vec<Case>) {
    use python_array::prelude::PyRepr;
    use sci_rs::fftpack as fp;
    let xs: [Vec<f64>; 4] = [
        vec![1.0, 2.0, 0.5, -1.0, 3.0, 2.0],
        vec![1.0, 2.0, 0.5, -1.0, 3.0, 2.0, 0.7],
        vec![0.5, -0.25, 1.5, 2.0],
        vec![2.0, 1.0, -1.0, 0.0, 1.5, 3.0, -2.0, 0.25],
    ];
    let list = |v: &[f64]| {
        format!(
            "[{}]",
            v.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
        )
    };
    let group = |rows: Vec<String>| format!("[{}]", rows.join(", "));
    cases.push(case("ft.fftpack_convolve", move || {
        use sci_rs::fftpack::convolve::{convolve, convolve_z, init_convolution_kernel};
        let kf = |k: i64| (k as f64).powf(1.5) / 3.0 + 0.1;
        let inputs: [Vec<f64>; 2] = [
            vec![1.0, 2.0, -1.0, 0.5, 3.0, 2.0, -2.0, 1.0],
            vec![0.5, 1.5, -2.0, 3.0, 1.0, -1.0, 2.0],
        ];
        let mut rows = Vec::new();
        for x in &inputs {
            for d in 0..5 {
                let om = init_convolution_kernel(x.len(), kf, d, None);
                rows.push(group(vec![
                    list(&om),
                    list(&convolve(x, &om, false).expect("c")),
                    list(&convolve(x, &om, true).expect("c")),
                    list(
                        &convolve_z(
                            x,
                            &om,
                            &om.iter().rev().map(|v| v * 0.3 + 0.1).collect::<Vec<_>>(),
                        )
                        .expect("c"),
                    ),
                ]));
            }
        }
        rows.push(list(&init_convolution_kernel(8, kf, 0, Some(true))));
        group(rows)
    }));
    let xa = xs.clone();
    cases.push(case("ft.fftpack_rfft", move || {
        group(
            xa.iter()
                .map(|x| {
                    let r = fp::rfft(x).expect("rfft");
                    group(vec![
                        list(&r),
                        list(&fp::irfft(x).expect("irfft")),
                        list(&fp::irfft(&r).expect("irfft")),
                    ])
                })
                .collect(),
        )
    }));
    let xb = xs.clone();
    cases.push(case("ft.fftpack_diff", move || {
        group(
            xb.iter()
                .map(|x| {
                    group(
                        [
                            (1, 2.0 * std::f64::consts::PI),
                            (2, 2.0 * std::f64::consts::PI),
                            (3, 5.0),
                            (-1, 2.0 * std::f64::consts::PI),
                            (-2, 4.0),
                            (0, 2.0 * std::f64::consts::PI),
                        ]
                        .iter()
                        .map(|&(o, p)| list(&fp::diff(x, o, p).expect("diff")))
                        .collect(),
                    )
                })
                .collect(),
        )
    }));
    cases.push(case("ft.fftpack_pseudo", move || {
        let tp = 2.0 * std::f64::consts::PI;
        group(
            xs.iter()
                .map(|x| {
                    group(vec![
                        list(&fp::tilbert(x, 1.5, tp).expect("f")),
                        list(&fp::itilbert(x, 0.7, 5.0).expect("f")),
                        list(&fp::hilbert(x).expect("f")),
                        list(&fp::ihilbert(x).expect("f")),
                        list(&fp::cs_diff(x, 1.0, 2.0, tp).expect("f")),
                        list(&fp::sc_diff(x, 0.5, 1.5, 4.0).expect("f")),
                        list(&fp::ss_diff(x, 1.0, 2.0, tp).expect("f")),
                        list(&fp::cc_diff(x, 0.3, 1.1, 7.0).expect("f")),
                        list(&fp::shift(x, 0.3, tp).expect("f")),
                        list(&fp::shift(x, -1.2, 5.0).expect("f")),
                    ])
                })
                .collect(),
        )
    }));
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("ft."), &all_cases());
}
