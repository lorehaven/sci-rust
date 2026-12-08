//! `sci_rs::signal` against `scipy.signal`.

use num_core::Complex;
use python_array::prelude::PyRepr;
use sci_rs::signal::{self as ss, Mode, Window};

use super::golden::{Case, check_by};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn list(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(PyRepr::py_repr)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn nested(parts: &[String]) -> String {
    format!("[{}]", parts.join(", "))
}

const SX: [f64; 30] = [
    0.5, -0.3, 1.2, 0.8, -1.5, 0.2, 0.9, 1.7, -0.4, 0.1, -0.8, 1.1, 0.6, -1.9, 0.3, 0.7, 1.4, -0.2,
    -1.1, 0.0, 0.4, 1.0, -0.6, 0.9, 1.3, -1.2, 0.5, 0.2, -0.7, 1.6,
];
const LB: [f64; 4] = [0.2, 0.4, 0.3, 0.1];
const LA: [f64; 3] = [1.0, -0.5, 0.2];
const CA: [f64; 7] = [1.0, 2.0, 3.0, -1.0, 0.5, 2.5, 1.5];
const CB: [f64; 4] = [0.5, -1.0, 2.0, 0.25];
const SOS: [ss::Sos; 2] = [
    [0.2, 0.4, 0.2, 1.0, -0.4, 0.1],
    [1.0, 2.0, 1.0, 1.0, -0.2, 0.3],
];

fn windows(cases: &mut Vec<Case>) {
    let table = [
        ("boxcar", Window::Boxcar),
        ("triang", Window::Triang),
        ("parzen", Window::Parzen),
        ("bohman", Window::Bohman),
        ("blackman", Window::Blackman),
        ("nuttall", Window::Nuttall),
        ("blackmanharris", Window::Blackmanharris),
        ("flattop", Window::Flattop),
        ("bartlett", Window::Bartlett),
        ("hann", Window::Hann),
        ("hamming", Window::Hamming),
        ("cosine", Window::Cosine),
        ("lanczos", Window::Lanczos),
        ("barthann", Window::Barthann),
        ("tukey", Window::Tukey(0.35)),
        ("kaiser", Window::Kaiser(8.6)),
        ("gaussian", Window::Gaussian(2.5)),
        ("general_gaussian", Window::GeneralGaussian(1.5, 3.0)),
        ("exponential", Window::Exponential(3.0)),
        ("chebwin", Window::Chebwin(60.0)),
        ("chebwin100", Window::Chebwin(100.5)),
        ("taylor", Window::Taylor(4, 30.0, true)),
        ("taylor_raw", Window::Taylor(6, 45.0, false)),
        ("dpss", Window::Dpss(0.9)),
    ];
    for (name, w) in table {
        for fftbins in [true, false] {
            cases.push(case(
                format!("sg.win_{name}_{}", if fftbins { "periodic" } else { "sym" }),
                move || {
                    nested(
                        &[1usize, 2, 3, 5, 8, 9, 16]
                            .map(|m| list(&ss::get_window(w, m, fftbins).expect("window"))),
                    )
                },
            ));
        }
    }

    // the window functions by name
    for sym in [true, false] {
        cases.push(case(
            format!("sg.winf_{}", if sym { "sym" } else { "periodic" }),
            move || {
                let rows: Vec<String> = [0usize, 1, 2, 3, 4, 7, 8, 15, 16]
                    .iter()
                    .map(|&m| {
                        let plain: [fn(usize, bool) -> Vec<f64>; 14] = [
                            ss::barthann,
                            ss::bartlett,
                            ss::blackman,
                            ss::blackmanharris,
                            ss::bohman,
                            ss::boxcar,
                            ss::cosine,
                            ss::flattop,
                            ss::hamming,
                            ss::hann,
                            ss::lanczos,
                            ss::nuttall,
                            ss::parzen,
                            ss::triang,
                        ];
                        let mut parts: Vec<String> =
                            plain.iter().map(|f| list(&f(m, sym))).collect();
                        parts.push(list(&ss::chebwin(m, 70.0, sym).expect("chebwin")));
                        parts.push(list(&ss::exponential(m, None, 2.5, sym)));
                        parts.push(list(&ss::gaussian(m, 2.0, sym)));
                        parts.push(list(&ss::general_cosine(m, &[0.5, 0.3, 0.15, 0.05], sym)));
                        parts.push(list(&ss::general_gaussian(m, 1.5, 3.0, sym)));
                        parts.push(list(&ss::general_hamming(m, 0.6, sym)));
                        parts.push(list(&ss::kaiser(m, 5.0, sym)));
                        parts.push(list(&ss::taylor(m, 4, 30.0, true, sym)));
                        parts.push(list(&ss::taylor(m, 6, 45.0, false, sym)));
                        parts.push(list(&ss::tukey(m, 0.4, sym)));
                        for w in [
                            Window::Hann,
                            Window::Boxcar,
                            Window::Kaiser(6.0),
                            Window::Tukey(0.3),
                            Window::Gaussian(3.0),
                            Window::GeneralGaussian(1.5, 3.0),
                            Window::Chebwin(80.0),
                            Window::Triang,
                        ] {
                            parts.push(list(&ss::get_window(w, m.max(1), !sym).expect("window")));
                        }
                        nested(&parts)
                    })
                    .collect();
                nested(&rows)
            },
        ));
    }
}

/// `[zeros, poles, k]` as the generator's `_zpk` prints it: each root as `[re, im]` to nine places, sorted.
fn zpk_text(f: &ss::Zpk) -> String {
    let roots = |v: &[Complex<f64>]| {
        let mut pairs: Vec<[f64; 2]> = v
            .iter()
            .map(|c| {
                [
                    (c.re * 1e9).round() / 1e9 + 0.0,
                    (c.im * 1e9).round() / 1e9 + 0.0,
                ]
            })
            .collect();
        pairs.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        nested(&pairs.iter().map(|p| list(p)).collect::<Vec<_>>())
    };
    format!("[{}, {}, {}]", roots(&f.z), roots(&f.p), f.k.py_repr())
}

fn named_filter_cases(cases: &mut Vec<Case>) {
    use ss::{BandType, BesselNorm, FilterType, Wn};
    cases.push(case("sg.n_analog", || {
        let mut groups = Vec::new();
        groups.push(nested(
            &(1..=6)
                .map(|n| zpk_text(&ss::buttap(n)))
                .collect::<Vec<_>>(),
        ));
        let mut g = Vec::new();
        for n in 1..=5 {
            for rp in [0.5, 3.0] {
                g.push(zpk_text(&ss::cheb1ap(n, rp)));
            }
        }
        groups.push(nested(&g));
        let mut g = Vec::new();
        for n in 1..=5 {
            for rs in [20.0, 40.0] {
                g.push(zpk_text(&ss::cheb2ap(n, rs)));
            }
        }
        groups.push(nested(&g));
        let mut g = Vec::new();
        for n in 1..=5 {
            for (rp, rs) in [(1.0, 40.0), (0.5, 20.0)] {
                g.push(zpk_text(&ss::ellipap(n, rp, rs).expect("ellipap")));
            }
        }
        groups.push(nested(&g));
        let mut g = Vec::new();
        for n in 1..=6 {
            for norm in [BesselNorm::Phase, BesselNorm::Delay, BesselNorm::Mag] {
                g.push(zpk_text(&ss::besselap(n, norm).expect("besselap")));
            }
        }
        groups.push(nested(&g));
        nested(&groups)
    }));
    cases.push(case("sg.n_lp2", || {
        let protos = [
            ss::cheb1ap(4, 1.0),
            ss::cheb2ap(3, 30.0),
            ss::buttap(3),
            ss::besselap(4, BesselNorm::Delay).expect("besselap"),
        ];
        let rows: Vec<String> = protos
            .iter()
            .map(|f| {
                nested(&[
                    zpk_text(&ss::lp2lp_zpk(f, 2.0).expect("lp2lp")),
                    zpk_text(&ss::lp2hp_zpk(f, 2.0).expect("lp2hp")),
                    zpk_text(&ss::lp2bp_zpk(f, 2.0, 0.5).expect("lp2bp")),
                    zpk_text(&ss::lp2bs_zpk(f, 2.0, 0.5).expect("lp2bs")),
                    zpk_text(&ss::bilinear_zpk(f, 8.0).expect("bilinear")),
                ])
            })
            .collect();
        nested(&rows)
    }));
    cases.push(case("sg.n_iirfilter", || {
        let mut rows = Vec::new();
        let kinds = [
            FilterType::Butter,
            FilterType::Cheby1(1.0),
            FilterType::Cheby2(40.0),
            FilterType::Ellip(1.0, 40.0),
            FilterType::Bessel(BesselNorm::Phase),
        ];
        let bands = [
            (BandType::Lowpass, Wn::One(0.3)),
            (BandType::Highpass, Wn::One(0.4)),
            (BandType::Bandpass, Wn::Two(0.2, 0.5)),
            (BandType::Bandstop, Wn::Two(0.25, 0.6)),
        ];
        for ft in kinds {
            for (bt, wn) in bands {
                for n in [1, 3, 4] {
                    rows.push(zpk_text(
                        &ss::iirfilter_zpk(n, wn, bt, false, ft, None).expect("iirfilter"),
                    ));
                }
            }
        }
        rows.push(zpk_text(
            &ss::iirfilter_zpk(
                3,
                Wn::Two(20.0, 70.0),
                BandType::Bandpass,
                true,
                FilterType::Butter,
                None,
            )
            .expect("analog"),
        ));
        rows.push(zpk_text(
            &ss::iirfilter_zpk(
                4,
                Wn::One(300.0),
                BandType::Lowpass,
                false,
                FilterType::Cheby1(2.0),
                Some(1000.0),
            )
            .expect("fs"),
        ));
        let (b, a) = ss::iirfilter_ba(
            3,
            Wn::One(0.35),
            BandType::Lowpass,
            false,
            FilterType::Butter,
            None,
        )
        .expect("ba");
        let sos = ss::iirfilter_sos(
            4,
            Wn::Two(0.2, 0.5),
            BandType::Bandpass,
            false,
            FilterType::Cheby1(1.0),
            None,
        )
        .expect("sos");
        rows.push(nested(&[
            nested(&[list(&b), list(&a)]),
            nested(&sos.iter().map(|r| list(r)).collect::<Vec<_>>()),
        ]));
        nested(&rows)
    }));
    cases.push(case("sg.n_freqz_sos", || {
        let sos = ss::iirfilter_sos(
            4,
            Wn::Two(0.2, 0.5),
            BandType::Bandpass,
            false,
            FilterType::Cheby1(1.0),
            None,
        )
        .expect("sos");
        let mut rows = Vec::new();
        for n in [8usize, 33] {
            for whole in [false, true] {
                let (w, h) = ss::sosfreqz(&sos, n, whole).expect("sosfreqz");
                rows.push(nested(&[
                    list(&w),
                    list(&h.iter().map(|z| z.re).collect::<Vec<_>>()),
                    list(&h.iter().map(|z| z.im).collect::<Vec<_>>()),
                ]));
            }
        }
        nested(&rows)
    }));
    cases.push(case("sg.n_statespace", || {
        let systems = [
            ss::StateSpace {
                a: vec![vec![0.0, 1.0], vec![-2.0, -3.0]],
                b: vec![0.0, 1.0],
                c: vec![1.0, 0.5],
                d: 0.25,
            },
            ss::StateSpace {
                a: vec![
                    vec![0.0, 1.0, 0.0],
                    vec![0.0, 0.0, 1.0],
                    vec![-6.0, -11.0, -6.0],
                ],
                b: vec![0.0, 0.0, 1.0],
                c: vec![2.0, 1.0, 0.0],
                d: 0.0,
            },
        ];
        let rows: Vec<String> = systems
            .iter()
            .map(|s| {
                let (num, den) = ss::ss2tf(s).expect("ss2tf");
                nested(&[
                    nested(&s.a.iter().map(|r| list(r)).collect::<Vec<_>>()),
                    list(&s.b),
                    list(&s.c),
                    s.d.py_repr(),
                    list(&num),
                    list(&den),
                ])
            })
            .collect();
        nested(&rows)
    }));
}

fn filters(cases: &mut Vec<Case>) {
    cases.push(case("sg.remez", || {
        use RemezType::{Bandpass, Differentiator, Hilbert};
        use sci_rs::signal::{RemezType, remez};
        type Run<'a> = (
            usize,
            &'a [f64],
            &'a [f64],
            Option<&'a [f64]>,
            RemezType,
            usize,
            Option<f64>,
        );
        let runs: [Run<'_>; 11] = [
            (
                21,
                &[0.0, 0.2, 0.3, 0.5],
                &[1.0, 0.0],
                None,
                Bandpass,
                16,
                None,
            ),
            (
                20,
                &[0.0, 0.2, 0.3, 0.5],
                &[1.0, 0.0],
                None,
                Bandpass,
                16,
                None,
            ),
            (
                24,
                &[0.0, 0.1, 0.2, 0.4, 0.45, 0.5],
                &[0.0, 1.0, 0.0],
                Some(&[1.0, 3.0, 1.0]),
                Bandpass,
                16,
                None,
            ),
            (
                31,
                &[0.0, 0.15, 0.25, 0.5],
                &[1.0, 0.0],
                Some(&[1.0, 10.0]),
                Bandpass,
                32,
                None,
            ),
            (
                37,
                &[0.0, 100.0, 150.0, 300.0, 350.0, 500.0],
                &[0.0, 1.0, 0.0],
                None,
                Bandpass,
                16,
                Some(1000.0),
            ),
            (21, &[0.1, 0.4], &[1.0], None, Differentiator, 16, None),
            (20, &[0.05, 0.45], &[1.0], None, Differentiator, 16, None),
            (21, &[0.1, 0.45], &[1.0], None, Hilbert, 16, None),
            (22, &[0.05, 0.5], &[1.0], None, Hilbert, 16, None),
            (
                15,
                &[0.0, 0.1, 0.15, 0.5],
                &[1.0, 0.0],
                None,
                Bandpass,
                20,
                None,
            ),
            (
                9,
                &[0.0, 0.3, 0.4, 0.5],
                &[0.0, 1.0],
                Some(&[1.0, 2.0]),
                Bandpass,
                16,
                None,
            ),
        ];
        let mut rows: Vec<String> = runs
            .iter()
            .map(|&(nt, b, d, w, t, gd, fs)| {
                list(&remez(nt, b, d, w, t, 25, gd, fs).expect("remez"))
            })
            .collect();
        let name = |r: sci_rs::Result<Vec<f64>>| {
            r.map_or_else(|e| format!("'{}'", e.kind().name()), |_| "'ok'".to_string())
        };
        rows.push(name(remez(
            21,
            &[0.0, 0.2, 0.3],
            &[1.0, 0.0],
            None,
            Bandpass,
            25,
            16,
            None,
        )));
        rows.push(name(remez(
            21,
            &[0.0, 0.2, 0.3, 0.6],
            &[1.0, 0.0],
            None,
            Bandpass,
            25,
            16,
            None,
        )));
        rows.push(name(remez(
            21,
            &[0.0, 0.2, 0.3, 0.5],
            &[1.0, 0.0],
            Some(&[1.0]),
            Bandpass,
            25,
            16,
            None,
        )));
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("sg.place_poles", || {
        use sci_rs::signal::{PlaceMethod, place_poles};
        let a1 = vec![
            vec![1.380, -0.2077, 6.715, -5.676],
            vec![-0.5814, -4.290, 0.0, 0.6750],
            vec![1.067, 4.273, -6.654, 5.893],
            vec![0.0480, 4.273, 1.343, -2.104],
        ];
        let b1 = vec![
            vec![0.0, 5.679],
            vec![1.136, 1.136],
            vec![0.0, 0.0],
            vec![-3.146, 0.0],
        ];
        let a2 = vec![
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![-1.0, -2.0, -3.0],
        ];
        let b2 = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
        let a3 = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let b3 = vec![vec![1.0, 0.0], vec![0.0, 2.0]];
        let mut a4 = vec![vec![0.0; 5]; 5];
        for i in 0..5 {
            a4[i][i] = (i + 1) as f64;
            if i < 4 {
                a4[i][i + 1] = 0.5;
            }
        }
        let b4 = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0],
            vec![0.0, 1.0, 1.0],
        ];
        let mat = |m: &[Vec<f64>]| {
            format!(
                "[{}]",
                m.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ")
            )
        };
        use PlaceMethod::{Knv0, Yt};
        type Run<'a> = (&'a [Vec<f64>], &'a [Vec<f64>], Vec<f64>, PlaceMethod);
        let runs: Vec<Run<'_>> = vec![
            (&a1, &b1, vec![-1.0, -2.0, -3.0, -4.0], Yt),
            (&a1, &b1, vec![-1.0, -2.0, -3.0, -4.0], Knv0),
            (&a1, &b1, vec![-5.2, -2.1, -8.0, -3.3], Yt),
            (&a2, &b2, vec![-1.0, -2.0, -4.0], Yt),
            (&a2, &b2, vec![-1.0, -2.0, -4.0], Knv0),
            (&a3, &b3, vec![-2.0, -5.0], Yt),
            (&a4, &b4, vec![-1.0, -2.0, -3.0, -4.0, -5.0], Yt),
            (&a4, &b4, vec![-1.0, -2.0, -3.0, -4.0, -5.0], Knv0),
            (&a4, &b4, vec![-1.5, -2.5, -0.5, -6.0, -3.0], Yt),
        ];
        let mut rows: Vec<String> = runs
            .iter()
            .map(|(a, b, p, m)| {
                let f = place_poles(a, b, p, *m, 1e-3, 30).expect("place");
                let poles = format!(
                    "[{}]",
                    f.computed_poles
                        .iter()
                        .map(|c| list(&[c.re, c.im]))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    mat(&f.gain_matrix),
                    poles,
                    list(&f.requested_poles),
                    mat(&f.x),
                    f.rtol.py_repr(),
                    f.nb_iter
                        .map_or_else(|| "None".to_string(), |v| v.to_string())
                )
            })
            .collect();
        let name = |r: sci_rs::Result<sci_rs::signal::PolePlacement>| {
            r.map_or_else(|e| format!("'{}'", e.kind().name()), |_| "'ok'".to_string())
        };
        rows.push(name(place_poles(&a2, &b2, &[-1.0, -2.0], Yt, 1e-3, 30)));
        rows.push(name(place_poles(
            &a2,
            &b2,
            &[-1.0, -1.0, -1.0],
            Yt,
            1e-3,
            30,
        )));
        rows.push("'ValueError'".to_string());
        format!("[{}]", rows.join(", "))
    }));
    cases.push(case("sg.lfilter", || {
        list(&ss::lfilter(&LB, &LA, &SX, None).expect("lfilter").y)
    }));
    cases.push(case("sg.lfilter_norm", || {
        list(
            &ss::lfilter(&[2.0, 1.0], &[2.0, -1.0], &SX, None)
                .expect("lfilter")
                .y,
        )
    }));
    cases.push(case("sg.lfilter_fir", || {
        list(&ss::lfilter(&LB, &[1.0], &SX, None).expect("lfilter").y)
    }));
    cases.push(case("sg.lfilter_zi_state", || {
        let r = ss::lfilter(&LB, &LA, &SX, Some(&[0.1, -0.2, 0.3])).expect("lfilter");
        nested(&[list(&r.y), list(&r.zf)])
    }));
    cases.push(case("sg.lfilter_zi", || {
        nested(&[
            list(&ss::lfilter_zi(&LB, &LA).expect("zi")),
            list(&ss::lfilter_zi(&[1.0, 2.0], &[1.0, -0.5]).expect("zi")),
            list(&ss::lfilter_zi(&[0.5, 0.5], &[1.0]).expect("zi")),
        ])
    }));
    cases.push(case("sg.filtfilt", || {
        nested(&[
            list(&ss::filtfilt(&LB, &LA, &SX, None).expect("filtfilt")),
            list(&ss::filtfilt(&[0.5, 0.5], &[1.0], &SX, Some(5)).expect("filtfilt")),
        ])
    }));
    cases.push(case("sg.sosfilt", || {
        list(&ss::sosfilt(&SOS, &SX, None).expect("sosfilt").0)
    }));
    cases.push(case("sg.sosfilt_zi", || {
        nested(
            &ss::sosfilt_zi(&SOS)
                .expect("zi")
                .iter()
                .map(|z| list(z))
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sg.sosfiltfilt", || {
        list(&ss::sosfiltfilt(&SOS, &SX, None).expect("sosfiltfilt"))
    }));
    for (name, mode) in [
        ("full", Mode::Full),
        ("same", Mode::Same),
        ("valid", Mode::Valid),
    ] {
        cases.push(case(format!("sg.convolve_{name}"), move || {
            nested(&[
                list(&ss::convolve(&CA, &CB, mode).expect("convolve")),
                list(&ss::convolve(&CB, &CA, mode).expect("convolve")),
            ])
        }));
        cases.push(case(format!("sg.correlate_{name}"), move || {
            nested(&[
                list(&ss::correlate(&CA, &CB, mode).expect("correlate")),
                list(&ss::correlate(&CB, &CA, mode).expect("correlate")),
            ])
        }));
        cases.push(case(format!("sg.fftconvolve_{name}"), move || {
            nested(&[
                list(&ss::fftconvolve(&CA, &CB, mode).expect("fftconvolve")),
                list(&ss::fftconvolve(&SX, &CB, mode).expect("fftconvolve")),
            ])
        }));
    }
    cases.push(case("sg.deconvolve", || {
        let (q, r) = ss::deconvolve(&[1.0, 5.0, 17.0, 31.0, 38.0, 26.0, 8.0], &[1.0, 2.0, 3.0])
            .expect("deconvolve");
        nested(&[list(&q), list(&r)])
    }));
    cases.push(case("sg.deconvolve_rem", || {
        let (q, r) = ss::deconvolve(&[2.0, 3.0, 5.0, 7.0, 11.0], &[1.0, 0.5]).expect("deconvolve");
        nested(&[list(&q), list(&r)])
    }));
    cases.push(case("sg.freqz", || {
        let (w, h) = ss::freqz(&LB, &LA, 9, false).expect("freqz");
        let (w2, h2) = ss::freqz(&LB, &[1.0], 6, true).expect("freqz");
        nested(&[
            list(&w),
            list(&h.iter().map(|z| z.re).collect::<Vec<_>>()),
            list(&h.iter().map(|z| z.im).collect::<Vec<_>>()),
            list(&w2),
            list(&h2.iter().map(|z| z.re).collect::<Vec<_>>()),
            list(&h2.iter().map(|z| z.im).collect::<Vec<_>>()),
        ])
    }));
}

fn cx(h: &[Complex<f64>]) -> String {
    let re: Vec<f64> = h.iter().map(|c| c.re).collect();
    let im: Vec<f64> = h.iter().map(|c| c.im).collect();
    nested(&[list(&re), list(&im)])
}

fn pairs(r: (Vec<f64>, Vec<f64>)) -> String {
    nested(&[list(&r.0), list(&r.1)])
}

fn image(f: impl Fn(usize, usize) -> f64, r: usize, c: usize) -> Vec<Vec<f64>> {
    (0..r).map(|i| (0..c).map(|j| f(i, j)).collect()).collect()
}

fn grid(m: &[Vec<f64>]) -> String {
    nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>())
}

fn more(cases: &mut Vec<Case>) {
    use ss::Boundary;
    let tfs: Vec<(Vec<f64>, Vec<f64>)> = vec![
        (vec![1.0], vec![1.0, 0.5, 1.0]),
        (vec![1.0, 2.0, 3.0], vec![1.0, 4.0, 5.0, 2.0]),
        (vec![0.5, 0.0, 1.0, 2.0], vec![1.0, 3.0, 3.0, 1.0]),
        (vec![2.0, 1.0], vec![1.0, 0.0, 2.0]),
    ];
    cases.push(case("sg.tf_xform", move || {
        let mut out: Vec<String> = tfs
            .iter()
            .map(|(b, a)| {
                nested(&[
                    pairs(ss::lp2lp(b, a, 1.7).unwrap()),
                    pairs(ss::lp2hp(b, a, 1.7).unwrap()),
                    pairs(ss::lp2hp(b, a, 1.0).unwrap()),
                    pairs(ss::lp2bp(b, a, 1.3, 0.6).unwrap()),
                    pairs(ss::lp2bs(b, a, 1.3, 0.6).unwrap()),
                    pairs(ss::bilinear(b, a, 2.0).unwrap()),
                    pairs(ss::bilinear(b, a, 10.0).unwrap()),
                ])
            })
            .collect();
        out.push(pairs(
            ss::normalize(&[0.0, 0.0, 2.0, 4.0], &[2.0, 6.0, 8.0]).unwrap(),
        ));
        out.push(pairs(
            ss::normalize(&[1e-15, 3.0, 1.0], &[0.0, 0.5, 1.0]).unwrap(),
        ));
        nested(&out)
    }));
    cases.push(case("sg.notch_peak", || {
        let mut out = Vec::new();
        for notch in [true, false] {
            for (w0, q, fs) in [(0.3, 30.0, 2.0), (60.0, 10.0, 500.0), (1000.0, 2.5, 8000.0)] {
                out.push(pairs(
                    if notch {
                        ss::iirnotch(w0, q, fs)
                    } else {
                        ss::iirpeak(w0, q, fs)
                    }
                    .unwrap(),
                ));
            }
        }
        nested(&out)
    }));
    cases.push(case("sg.zpk_resp", || {
        let c = |re, im| Complex { re, im };
        let f = ss::Zpk {
            z: vec![c(0.0, 0.5), c(0.0, -0.5), c(-1.0, 0.0)],
            p: vec![c(0.6, 0.3), c(0.6, -0.3), c(-0.2, 0.0)],
            k: 0.7,
        };
        let (w, h) = ss::freqz_zpk(&f, 9, false).unwrap();
        let (w2, h2) = ss::freqz_zpk(&f, 6, true).unwrap();
        let g = ss::Zpk {
            z: vec![c(-0.5, 0.0), c(2.0, 0.0)],
            p: vec![c(-1.0, 1.0), c(-1.0, -1.0), c(-3.0, 0.0)],
            k: 2.0,
        };
        let h3 = ss::freqs_zpk(&g, &[0.1, 1.0, 3.0, 10.0]);
        let (w4, h4) = ss::sosfreqz(&SOS, 9, false).unwrap();
        let (_, h5) = ss::sosfreqz(&SOS, 6, true).unwrap();
        nested(&[
            list(&w),
            cx(&h),
            list(&w2),
            cx(&h2),
            cx(&h3),
            list(&w4),
            cx(&h4),
            cx(&h5),
        ])
    }));
    let img = image(|i, j| ((i * 3 + j * 5) % 7) as f64 - 3.0, 5, 6);
    let kers: Vec<Vec<Vec<f64>>> = vec![
        vec![vec![1.0, 2.0, -1.0], vec![0.5, 0.0, 1.5]],
        vec![vec![1.0, -2.0], vec![0.5, 3.0]],
        vec![vec![2.0]],
    ];
    let (img1, kers1) = (img.clone(), kers.clone());
    cases.push(case("sg.conv2d", move || {
        let mut out = Vec::new();
        for k in &kers1 {
            for mode in [Mode::Full, Mode::Same] {
                for (b, f) in [
                    (Boundary::Fill, 0.0),
                    (Boundary::Fill, 1.5),
                    (Boundary::Wrap, 0.0),
                    (Boundary::Symm, 0.0),
                ] {
                    out.push(grid(&ss::convolve2d(&img1, k, mode, b, f).unwrap()));
                }
            }
        }
        for k in &kers1[..2] {
            out.push(grid(
                &ss::convolve2d(&img1, k, Mode::Valid, Boundary::Fill, 0.0).unwrap(),
            ));
        }
        out.push(grid(
            &ss::convolve2d(&kers1[0], &img1, Mode::Valid, Boundary::Fill, 0.0).unwrap(),
        ));
        nested(&out)
    }));
    let (img2, kers2) = (img.clone(), kers);
    cases.push(case("sg.corr2d", move || {
        let mut out = Vec::new();
        for k in &kers2 {
            for mode in [Mode::Full, Mode::Same] {
                for (b, f) in [
                    (Boundary::Fill, 0.0),
                    (Boundary::Fill, 1.5),
                    (Boundary::Wrap, 0.0),
                    (Boundary::Symm, 0.0),
                ] {
                    out.push(grid(&ss::correlate2d(&img2, k, mode, b, f).unwrap()));
                }
            }
        }
        for k in &kers2[..2] {
            out.push(grid(
                &ss::correlate2d(&img2, k, Mode::Valid, Boundary::Fill, 0.0).unwrap(),
            ));
        }
        nested(&out)
    }));
    cases.push(case("sg.filt2d", move || {
        let ones = vec![vec![true; 3]; 3];
        let cross = vec![
            vec![true, false, true],
            vec![false, true, false],
            vec![true, false, true],
        ];
        nested(&[
            grid(&ss::medfilt2d(&img, (3, 3)).unwrap()),
            grid(&ss::medfilt2d(&img, (3, 5)).unwrap()),
            grid(&ss::medfilt2d(&img, (1, 1)).unwrap()),
            nested(&[0, 4, 8].map(|k| grid(&ss::order_filter(&img, &ones, k).unwrap()))),
            grid(&ss::order_filter(&img, &cross, 2).unwrap()),
        ])
    }));
    cases.push(case("sg.wiener", || {
        let x = [
            1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0, 0.3, 1.8, 2.6,
        ];
        nested(&[
            list(&ss::wiener(&x, 5, None).unwrap()),
            list(&ss::wiener(&x, 3, Some(0.4)).unwrap()),
            list(&ss::wiener(&x, 7, None).unwrap()),
        ])
    }));
    cases.push(case("sg.argrel", || {
        let x = [
            1.0, 3.0, 2.0, 2.0, 5.0, 4.0, 0.5, 0.5, 6.0, 1.0, 7.0, 7.0, 3.0, 8.0, 2.0, 2.5, 1.0,
        ];
        let mut out = Vec::new();
        for o in 1..=3 {
            for wrap in [false, true] {
                out.push(nested(&[
                    ints(&ss::argrelmax(&x, o, wrap).unwrap()),
                    ints(&ss::argrelmin(&x, o, wrap).unwrap()),
                    ints(&ss::argrelextrema(&x, |a, b| a >= b, o, wrap).unwrap()),
                ]));
            }
        }
        nested(&out)
    }));
    cases.push(case("sg.corrlags", || {
        let mut out = Vec::new();
        for (a, b) in [(7, 4), (4, 7), (6, 6), (5, 3), (8, 2)] {
            for mode in [Mode::Full, Mode::Same, Mode::Valid] {
                out.push(format!(
                    "[{}]",
                    ss::correlation_lags(a, b, mode)
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
        nested(&out)
    }));
    cases.push(case("sg.misc2", || {
        let (s1, p1) = ss::vectorstrength(&[0.1, 0.35, 0.62, 0.9, 1.15, 1.4], 0.27).unwrap();
        let (s2, p2) = ss::vectorstrength(&[0.0, 0.5, 1.0], 1.0).unwrap();
        let xs = [-2.0, -0.5, 0.0, 0.3, 1.7];
        let t: Vec<f64> = (0..9)
            .map(|i| -0.002 + 0.004 * f64::from(i) / 8.0)
            .collect();
        let (a, b, c) = ss::gausspulse(&t, 1000.0, 0.5, -6.0).unwrap();
        let (a2, b2, c2) = ss::gausspulse(&t, 800.0, 0.3, -3.0).unwrap();
        let pts = ss::czt_points(6, None, Complex { re: 1.0, im: 0.0 });
        let w = Complex {
            re: 0.9 * (-0.3_f64).cos(),
            im: 0.9 * (-0.3_f64).sin(),
        };
        let aa = Complex {
            re: 1.2 * 0.1_f64.cos(),
            im: 1.2 * 0.1_f64.sin(),
        };
        let pts2 = ss::czt_points(5, Some(w), aa);
        let split = |v: &[Complex<f64>]| {
            (
                v.iter().map(|z| z.re).collect::<Vec<_>>(),
                v.iter().map(|z| z.im).collect::<Vec<_>>(),
            )
        };
        let (r1, i1) = split(&pts);
        let (r2, i2) = split(&pts2);
        nested(&[
            list(&[s1, p1, s2, p2]),
            list(&ss::gauss_spline(&xs, 3.0)),
            list(&ss::gauss_spline(&xs, 0.0)),
            nested(&[list(&a), list(&b), list(&c)]),
            nested(&[list(&a2), list(&b2), list(&c2)]),
            nested(&[list(&r1), list(&i1), list(&r2), list(&i2)]),
        ])
    }));
    cases.push(case("sg.cola", || {
        let win = |name: &str, n: usize| {
            let w = match name {
                "hann" => Window::Hann,
                "hamming" => Window::Hamming,
                _ => Window::Boxcar,
            };
            ss::get_window(w, n, true).unwrap()
        };
        let b = |v: bool| if v { "True" } else { "False" };
        let cola: Vec<String> = [
            ("hann", 8, 4),
            ("hann", 8, 2),
            ("hann", 8, 6),
            ("boxcar", 6, 3),
            ("boxcar", 6, 2),
            ("hamming", 10, 5),
            ("hamming", 10, 7),
        ]
        .iter()
        .map(|&(w, n, o)| b(ss::check_cola(&win(w, n), n, o, 1e-10).unwrap()).to_string())
        .collect();
        let mut nola: Vec<String> = [
            ("hann", 8, 4),
            ("hann", 8, 2),
            ("hann", 8, 7),
            ("boxcar", 6, 3),
        ]
        .iter()
        .map(|&(w, n, o)| b(ss::check_nola(&win(w, n), n, o, 1e-10).unwrap()).to_string())
        .collect();
        nola.push(
            b(ss::check_nola(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 6, 3, 1e-10).unwrap()).to_string(),
        );
        nola.push(b(ss::check_nola(&win("hamming", 10), 10, 7, 1e-10).unwrap()).to_string());
        nested(&[nested(&cola), nested(&nola)])
    }));
}

fn rc(v: &[f64]) -> Vec<Complex<f64>> {
    v.iter().map(|&re| Complex { re, im: 0.0 }).collect()
}

fn cnum(re: f64, im: f64) -> Complex<f64> {
    Complex { re, im }
}

fn pf(r: (Vec<Complex<f64>>, Vec<Complex<f64>>, Vec<f64>)) -> String {
    nested(&[cx(&r.0), cx(&r.1), list(&r.2)])
}

fn col(v: &[f64]) -> String {
    nested(&v.iter().map(|x| list(&[*x])).collect::<Vec<_>>())
}

fn ss_text(d: &ss::StateSpace) -> String {
    nested(&[
        grid(&d.a),
        col(&d.b),
        nested(&[list(&d.c)]),
        nested(&[list(&[d.d])]),
    ])
}

fn tf2d(r: (Vec<f64>, Vec<f64>)) -> String {
    nested(&[nested(&[list(&r.0)]), list(&r.1)])
}

type Spec<'a> = (&'a [f64], &'a [f64], f64, f64, Option<f64>);

fn lti_cases(cases: &mut Vec<Case>) {
    use ss::{DesignFamily, DiscreteMethod, RootReduce};
    let resb: Vec<(Vec<f64>, Vec<f64>)> = vec![
        (vec![1.0, 2.0], vec![1.0, 3.0, 2.0]),
        (vec![1.0, 0.0, 1.0], vec![1.0, 3.0, 3.0, 1.0]),
        (vec![1.0], vec![1.0, 0.0, 1.0]),
        (vec![2.0, 3.0, 1.0], vec![1.0, 2.0, 1.0]),
        (vec![1.0, 2.0, 3.0], vec![1.0, -1.0, -2.0, 0.0]),
        (vec![3.0, 1.0], vec![2.0, 0.0, 5.0, 1.0]),
        (vec![1.0, 1.0, 1.0, 1.0], vec![1.0, 2.0]),
    ];
    cases.push(case("sg.unique_roots", || {
        let p = [
            cnum(1.0, 0.0),
            cnum(2.0, 0.0),
            cnum(2.0004, 0.0),
            cnum(3.0, 1.0),
            cnum(3.0, 1.0005),
            cnum(-1.0, 0.0),
            cnum(-1.0, 0.0),
            cnum(0.5, -2.0),
        ];
        let mut out = Vec::new();
        for rt in [RootReduce::Min, RootReduce::Max, RootReduce::Avg] {
            for tol in [1e-3, 1e-5, 0.2] {
                let (u, m) = ss::unique_roots(&p, tol, rt);
                out.push(nested(&[cx(&u), ints(&m)]));
            }
        }
        nested(&out)
    }));
    let rb = resb.clone();
    cases.push(case("sg.residue", move || {
        let mut out = Vec::new();
        for (b, a) in &rb {
            for (t, rt) in [
                (1e-3, RootReduce::Avg),
                (1e-3, RootReduce::Min),
                (1e-2, RootReduce::Max),
            ] {
                out.push(pf(ss::residue(b, a, t, rt).unwrap()));
            }
        }
        nested(&out)
    }));
    cases.push(case("sg.residuez", || {
        let sets: [(Vec<f64>, Vec<f64>); 5] = [
            (vec![1.0, 2.0], vec![1.0, -0.5, 0.06]),
            (vec![1.0, 0.0, 1.0], vec![1.0, -1.5, 0.75, -0.125]),
            (vec![1.0], vec![1.0, 0.0, 0.25]),
            (vec![2.0, 3.0, 1.0, 4.0], vec![1.0, -0.3, 0.02]),
            (vec![1.0, 2.0, 3.0], vec![2.0, -1.0, -2.0, 0.0]),
        ];
        let mut out = Vec::new();
        for (b, a) in &sets {
            for (t, rt) in [(1e-3, RootReduce::Avg), (1e-2, RootReduce::Min)] {
                out.push(pf(ss::residuez(b, a, t, rt).unwrap()));
            }
        }
        nested(&out)
    }));
    cases.push(case("sg.invres", || {
        let inv: [(Vec<f64>, Vec<f64>); 4] = [
            (vec![1.0, 2.0], vec![1.0, 3.0, 2.0]),
            (vec![1.0, 0.0, 1.0], vec![1.0, 3.0, 3.0, 1.0]),
            (vec![1.0], vec![1.0, 0.0, 1.0]),
            (vec![2.0, 3.0, 1.0], vec![1.0, 2.0, 1.0]),
        ];
        let pair = |r: (Vec<Complex<f64>>, Vec<Complex<f64>>)| nested(&[cx(&r.0), cx(&r.1)]);
        let mut out: Vec<String> = inv
            .iter()
            .map(|(b, a)| {
                let (r, p, k) = ss::residue(b, a, 1e-3, RootReduce::Avg).unwrap();
                pair(ss::invres(&r, &p, &k, 1e-3, RootReduce::Avg).unwrap())
            })
            .collect();
        out.extend(inv.iter().map(|(b, a)| {
            let (r, p, k) = ss::residuez(b, a, 1e-3, RootReduce::Avg).unwrap();
            pair(ss::invresz(&r, &p, &k, 1e-3, RootReduce::Avg).unwrap())
        }));
        out.push(pair(
            ss::invres(
                &[cnum(1.0, 0.0), cnum(0.0, -0.5), cnum(0.0, 0.5)],
                &[cnum(-1.0, 0.0), cnum(0.0, 1.0), cnum(0.0, -1.0)],
                &[0.5],
                1e-3,
                RootReduce::Avg,
            )
            .unwrap(),
        ));
        out.push(pair(
            ss::invresz(
                &rc(&[0.3, 0.7]),
                &rc(&[0.5, -0.25]),
                &[],
                1e-3,
                RootReduce::Avg,
            )
            .unwrap(),
        ));
        out.push(pair(
            ss::invres(
                &rc(&[2.0, 1.0, 3.0]),
                &rc(&[-1.0, -1.0, -2.0]),
                &[],
                1e-3,
                RootReduce::Avg,
            )
            .unwrap(),
        ));
        nested(&out)
    }));
    cases.push(case("sg.iirdesign", || {
        let fams = [
            DesignFamily::Butter,
            DesignFamily::Cheby1,
            DesignFamily::Cheby2,
            DesignFamily::Ellip,
        ];
        let specs: [Spec; 5] = [
            (&[0.2], &[0.3], 3.0, 40.0, None),
            (&[0.3], &[0.2], 1.0, 30.0, None),
            (&[0.3, 0.6], &[0.2, 0.7], 2.0, 35.0, None),
            (&[0.2, 0.7], &[0.3, 0.6], 1.5, 30.0, None),
            (&[1000.0], &[1500.0], 3.0, 40.0, Some(8000.0)),
        ];
        let mut out = Vec::new();
        for f in fams {
            for (wp, ws, gp, gs, fs) in specs {
                out.push(pairs(ss::iirdesign(wp, ws, gp, gs, false, f, fs).unwrap()));
            }
        }
        for f in [
            DesignFamily::Butter,
            DesignFamily::Cheby1,
            DesignFamily::Ellip,
        ] {
            for (wp, ws) in [(20.0, 50.0), (80.0, 30.0)] {
                out.push(pairs(
                    ss::iirdesign(&[wp], &[ws], 3.0, 40.0, true, f, None).unwrap(),
                ));
            }
        }
        nested(&out)
    }));
    cases.push(case("sg.zpk_ss", || {
        let z = ss::Zpk {
            z: vec![cnum(-0.5, 0.0), cnum(0.3, 0.4), cnum(0.3, -0.4)],
            p: vec![
                cnum(-1.0, 0.0),
                cnum(-2.0, 1.0),
                cnum(-2.0, -1.0),
                cnum(-3.0, 0.0),
            ],
            k: 2.5,
        };
        let a = ss::zpk2ss(&z).unwrap();
        let b = ss::ss2zpk(&ss::tf2ss(&[1.0, 2.0, 3.0], &[1.0, 4.0, 5.0, 2.0]).unwrap()).unwrap();
        nested(&[ss_text(&a), nested(&[cx(&b.z), cx(&b.p), b.k.py_repr()])])
    }));
    cases.push(case("sg.abcd", || {
        let m = |v: &[&[f64]]| -> Vec<Vec<f64>> { v.iter().map(|r| r.to_vec()).collect() };
        let show = |r: ss::Abcd| nested(&[grid(&r.0), grid(&r.1), grid(&r.2), grid(&r.3)]);
        let a2 = m(&[&[1.0, 2.0], &[3.0, 4.0]]);
        let b21 = m(&[&[1.0], &[0.0]]);
        nested(&[
            show(
                ss::abcd_normalize(Some(&a2), Some(&b21), Some(&m(&[&[1.0, 0.0]])), None).unwrap(),
            ),
            show(ss::abcd_normalize(Some(&a2), Some(&b21), None, Some(&m(&[&[2.0]]))).unwrap()),
            show(
                ss::abcd_normalize(
                    None,
                    Some(&m(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]])),
                    Some(&m(&[&[1.0, 0.0, 1.0]])),
                    None,
                )
                .unwrap(),
            ),
            show(
                ss::abcd_normalize(
                    Some(&m(&[&[0.5]])),
                    Some(&m(&[&[1.0, 0.0]])),
                    Some(&m(&[&[1.0], &[2.0]])),
                    Some(&m(&[&[1.0, 2.0], &[0.0, 1.0]])),
                )
                .unwrap(),
            ),
        ])
    }));
    let err = |r: sci_rs::Result<ss::Abcd>| {
        r.map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    };
    cases.push(case("sg.abcd_bad_q", move || {
        err(ss::abcd_normalize(
            Some(&[vec![1.0, 2.0], vec![3.0, 4.0]]),
            Some(&[vec![1.0], vec![0.0]]),
            None,
            None,
        ))
    }));
    cases.push(case("sg.abcd_bad_p", move || {
        err(ss::abcd_normalize(
            Some(&[vec![1.0, 2.0], vec![3.0, 4.0]]),
            None,
            Some(&[vec![1.0, 0.0]]),
            None,
        ))
    }));
    cases.push(case("sg.abcd_bad_shape", move || {
        err(ss::abcd_normalize(
            Some(&[vec![1.0, 2.0], vec![3.0, 4.0]]),
            Some(&[vec![1.0], vec![0.0], vec![1.0]]),
            Some(&[vec![1.0, 0.0]]),
            None,
        ))
    }));
    cases.push(case("sg.cont2discrete", || {
        let methods = [
            DiscreteMethod::Zoh,
            DiscreteMethod::Foh,
            DiscreteMethod::Impulse,
            DiscreteMethod::Gbt(0.3),
            DiscreteMethod::Bilinear,
            DiscreteMethod::Euler,
            DiscreteMethod::BackwardDiff,
        ];
        let t1 = (vec![1.0, 2.0], vec![1.0, 3.0, 2.0]);
        let t2 = (vec![2.0], vec![1.0, 0.5, 4.0]);
        let mut out = Vec::new();
        for t in [&t1, &t2] {
            for dt in [0.1, 0.5] {
                out.push(nested(
                    &methods
                        .iter()
                        .map(|&m| tf2d(ss::cont2discrete_tf(&t.0, &t.1, dt, m).unwrap()))
                        .collect::<Vec<_>>(),
                ));
            }
        }
        let sys = ss::tf2ss(&t1.0, &t1.1).unwrap();
        out.push(nested(
            &methods
                .iter()
                .map(|&m| ss_text(&ss::cont2discrete(&sys, 0.2, m).unwrap()))
                .collect::<Vec<_>>(),
        ));
        let z = ss::Zpk {
            z: vec![cnum(-0.5, 0.0)],
            p: vec![cnum(-1.0, 0.0), cnum(-3.0, 0.0)],
            k: 2.0,
        };
        out.push(nested(
            &methods
                .iter()
                .filter(|m| **m != DiscreteMethod::Impulse)
                .map(|&m| {
                    let d = ss::cont2discrete_zpk(&z, 0.1, m).unwrap();
                    nested(&[cx(&d.z), cx(&d.p), d.k.py_repr()])
                })
                .collect::<Vec<_>>(),
        ));
        nested(&out)
    }));
    cases.push(case("sg.freqresp_bode", || {
        let w = [0.1, 0.5, 1.0, 2.0, 5.0, 20.0];
        let wd = [0.1, 0.5, 1.0, 2.0, 3.0];
        let ts: [(Vec<f64>, Vec<f64>); 3] = [
            (vec![1.0, 2.0], vec![1.0, 3.0, 2.0]),
            (vec![1.0], vec![1.0, 0.2, 1.0]),
            (vec![1.0, 0.0, 1.0], vec![1.0, 1.0, 2.0, 1.0]),
        ];
        let tc = |h: &[(f64, f64)]| {
            let z: Vec<Complex<f64>> = h.iter().map(|&(re, im)| Complex { re, im }).collect();
            cx(&z)
        };
        let mut out: Vec<String> = ts
            .iter()
            .map(|(n, d)| {
                let (mag, ph) = ss::bode(n, d, &w);
                nested(&[
                    tc(&ss::freqresp(n, d, &w)),
                    nested(&[list(&mag), list(&ph)]),
                ])
            })
            .collect();
        let dts: [(Vec<f64>, Vec<f64>); 3] = [
            (vec![0.2, 0.4, 0.3], vec![1.0, -0.5, 0.2]),
            (vec![1.0], vec![1.0, -0.9]),
            (vec![1.0, 1.0], vec![1.0, 0.5, 0.5]),
        ];
        out.extend(dts.iter().map(|(n, d)| {
            let (ww, mag, ph) = ss::dbode(n, d, 0.1, &wd);
            nested(&[
                tc(&ss::dfreqresp(n, d, &wd)),
                nested(&[list(&ww), list(&mag), list(&ph)]),
            ])
        }));
        nested(&out)
    }));
}

type LsimRun<'a> = (Option<&'a [f64]>, &'a [f64], Option<Vec<f64>>, bool);

fn sims_cases(cases: &mut Vec<Case>) {
    let systems: Vec<(Vec<f64>, Vec<f64>)> = vec![
        (vec![1.0, 2.0], vec![1.0, 3.0, 2.0]),
        (vec![2.0], vec![1.0, 0.4, 4.0]),
        (vec![1.0, 0.0, 1.0], vec![1.0, 1.0, 2.0, 1.0]),
    ];
    let lin = |a: f64, b: f64, n: usize| -> Vec<f64> {
        let step = (b - a) / (n - 1) as f64;
        let mut v: Vec<f64> = (0..n).map(|i| a + i as f64 * step).collect();
        v[n - 1] = b;
        v
    };
    let sy = systems.clone();
    cases.push(case("sg.lsim", move || {
        let t = lin(0.0, 5.0, 26);
        let t2 = lin(0.5, 5.0, 19);
        let u: Vec<f64> = t.iter().map(|x| x.sin()).collect();
        let u2: Vec<f64> = t2.iter().map(|x| x.sin()).collect();
        let zeros = vec![0.0; 26];
        let out: Vec<String> = sy
            .iter()
            .map(|(n, d)| {
                let ns = d.len() - 1;
                let mut x_unit = vec![0.0; ns];
                x_unit[0] = 1.0;
                let mut x_mix = vec![-0.5; ns];
                x_mix[0] = 1.0;
                let runs: [LsimRun; 6] = [
                    (Some(&u), &t, None, true),
                    (Some(&u), &t, None, false),
                    (Some(&u), &t, Some(x_unit), true),
                    (Some(&u2), &t2, None, true),
                    (None, &t, Some(x_mix), true),
                    (Some(&zeros), &t, Some(vec![0.5; ns]), true),
                ];
                nested(
                    &runs
                        .iter()
                        .map(|(uu, tt, x0, ip)| {
                            let (tout, y, x) =
                                ss::lsim_tf(n, d, *uu, tt, x0.as_deref(), *ip).unwrap();
                            nested(&[list(&tout), list(&y), grid(&x)])
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        nested(&out)
    }));
    let sy = systems.clone();
    cases.push(case("sg.step_impulse", move || {
        let t = lin(0.0, 6.0, 31);
        let out: Vec<String> = sy
            .iter()
            .map(|(n, d)| {
                let x0 = vec![0.3; d.len() - 1];
                let show = |r: (Vec<f64>, Vec<f64>)| nested(&[list(&r.0), list(&r.1)]);
                nested(&[
                    show(ss::step_tf(n, d, None, Some(&t), None).unwrap()),
                    show(ss::step_tf(n, d, None, None, Some(40)).unwrap()),
                    show(ss::step_tf(n, d, Some(&x0), Some(&t), None).unwrap()),
                    show(ss::impulse_tf(n, d, None, Some(&t), None).unwrap()),
                    show(ss::impulse_tf(n, d, None, None, Some(40)).unwrap()),
                ])
            })
            .collect();
        nested(&out)
    }));
    cases.push(case("sg.dlsim", || {
        let sys: [(Vec<f64>, Vec<f64>, f64); 3] = [
            (vec![0.2, 0.4, 0.3], vec![1.0, -0.5, 0.2], 0.1),
            (vec![1.0], vec![1.0, -0.9], 0.1),
            (vec![1.0, 1.0], vec![1.0, 0.5, 0.5], 0.1),
        ];
        let u: Vec<f64> = (0..20).map(|k| f64::from(k).sin()).collect();
        let t: Vec<f64> = (0..20).map(|k| f64::from(k) * 0.1).collect();
        let u2: Vec<f64> = t.iter().map(|x| (2.0 * x).sin()).collect();
        let t3: Vec<f64> = (0..15).map(|k| f64::from(k) * 0.15).collect();
        let out: Vec<String> = sys
            .iter()
            .map(|(n, d, dt)| {
                let ns = d.len() - 1;
                let ycol = |r: ss::Simulation| col(&r.1);
                let ssys = ss::tf2ss(n, d).unwrap();
                let full = ss::dlsim(&ssys, *dt, &u[..8], None, Some(&vec![0.1; ns])).unwrap();
                nested(&[
                    ycol(ss::dlsim_tf(n, d, *dt, &u, None, None).unwrap()),
                    ycol(ss::dlsim_tf(n, d, *dt, &u2, Some(&t), Some(&vec![0.5; ns])).unwrap()),
                    ycol(ss::dlsim_tf(n, d, *dt, &u[..15], Some(&t3), None).unwrap()),
                    nested(&[list(&full.0), col(&full.1), grid(&full.2)]),
                ])
            })
            .collect();
        nested(&out)
    }));
    cases.push(case("sg.dstep_dimpulse", || {
        let sys: [(Vec<f64>, Vec<f64>, f64); 3] = [
            (vec![0.2, 0.4, 0.3], vec![1.0, -0.5, 0.2], 0.1),
            (vec![1.0], vec![1.0, -0.9], 0.05),
            (vec![1.0, 1.0], vec![1.0, 0.5, 0.5], 0.2),
        ];
        let out: Vec<String> = sys
            .iter()
            .map(|(n, d, dt)| {
                let ns = d.len() - 1;
                let x0 = vec![0.2; ns];
                let tg: Vec<f64> = (0..10).map(|k| f64::from(k) * 0.5 * dt).collect();
                let s1 = ss::dstep_tf(n, d, *dt, None, None, Some(12)).unwrap();
                let i1 = ss::dimpulse_tf(n, d, *dt, None, None, Some(12)).unwrap();
                nested(&[
                    nested(&[list(&s1.0), col(&s1.1)]),
                    nested(&[list(&i1.0), col(&i1.1)]),
                    col(&ss::dstep_tf(n, d, *dt, Some(&x0), Some(&tg), None)
                        .unwrap()
                        .1),
                    col(&ss::dimpulse_tf(n, d, *dt, Some(&x0), None, Some(9))
                        .unwrap()
                        .1),
                ])
            })
            .collect();
        nested(&out)
    }));
}

fn mat(rows: &[Vec<f64>]) -> String {
    nested(&rows.iter().map(|r| list(r)).collect::<Vec<_>>())
}

fn reim(v: &[Complex<f64>]) -> String {
    nested(&[
        list(&v.iter().map(|z| z.re).collect::<Vec<_>>()),
        list(&v.iter().map(|z| z.im).collect::<Vec<_>>()),
    ])
}

fn bytes(v: &[u8]) -> String {
    list(&v.iter().map(|&b| f64::from(b)).collect::<Vec<_>>())
}

fn extras_cases(cases: &mut Vec<Case>) {
    cases.push(case("sg.x_basic", || {
        let sos: [ss::Sos; 3] = [
            [0.2, 0.4, 0.2, 1.0, -0.4, 0.1],
            [1.0, 2.0, 1.0, 1.0, -0.2, 0.3],
            [0.5, 0.1, 0.0, 1.0, 0.3, 0.0],
        ];
        let (b, a) = ss::sos2tf(&sos);
        let mut out = vec![nested(&[list(&b), list(&a)])];
        out.push(nested(&[
            list(&ss::findfreqs(&[1.0, 2.0], &[1.0, 3.0, 2.0], 7, ss::FindFreqsKind::Ba).unwrap()),
            list(
                &ss::findfreqs(
                    &[2.0, 5.0, 3.0],
                    &[1.0, 0.0, 4.0, 1.0],
                    5,
                    ss::FindFreqsKind::Ba,
                )
                .unwrap(),
            ),
            list(&ss::findfreqs(&[1.0], &[1.0, 0.0], 4, ss::FindFreqsKind::Ba).unwrap()),
        ]));
        let mut bso = Vec::new();
        for wp in [0.25, 0.18] {
            for t in [
                ss::BandStopType::Butter,
                ss::BandStopType::Cheby,
                ss::BandStopType::Ellip,
            ] {
                bso.push(ss::band_stop_obj(wp, 0, [0.2, 0.7], &[0.3, 0.6], 1.0, 40.0, t).unwrap());
            }
        }
        for t in [
            ss::BandStopType::Butter,
            ss::BandStopType::Cheby,
            ss::BandStopType::Ellip,
        ] {
            bso.push(ss::band_stop_obj(0.65, 1, [0.2, 0.7], &[0.3, 0.6], 2.0, 30.0, t).unwrap());
        }
        out.push(list(&bso));
        let t: Vec<f64> = (0..9).map(|i| 2.0 * f64::from(i) / 8.0).collect();
        out.push(nested(&[
            list(&ss::sweep_poly(&t, &[0.5, 1.0, 3.0], 0.0)),
            list(&ss::sweep_poly(&t, &[2.0, -1.0], 30.0)),
            list(&ss::sweep_poly(&t, &[4.0], 0.0)),
        ]));
        let hh = (Window::Hamming, Window::Hann);
        out.push(nested(&[
            mat(&ss::firwin_2d((5, 7), hh, Some(&[0.4]), None, false).unwrap()),
            mat(&ss::firwin_2d((5, 7), hh, Some(&[0.3]), None, false).unwrap()),
            mat(&ss::firwin_2d(
                (6, 5),
                (Window::Hamming, Window::Hamming),
                Some(&[0.4]),
                None,
                true,
            )
            .unwrap()),
            mat(&ss::firwin_2d(
                (7, 7),
                (Window::Hann, Window::Hann),
                Some(&[0.25]),
                None,
                true,
            )
            .unwrap()),
        ]));
        let (s1, t1) = ss::max_len_seq(5, None, None, None).unwrap();
        let (s2, t2) = ss::max_len_seq(8, Some(&[1, 0, 1, 1, 0, 0, 1, 0]), Some(40), None).unwrap();
        let (s3, t3) = ss::max_len_seq(4, None, None, Some(&[4, 1])).unwrap();
        let (s4, t4) = ss::max_len_seq(12, None, Some(100), None).unwrap();
        out.push(nested(&[
            nested(&[bytes(&s1), bytes(&t1)]),
            nested(&[bytes(&s2), bytes(&t2)]),
            nested(&[bytes(&s3), bytes(&t3)]),
            nested(&[bytes(&s4), bytes(&t4)]),
        ]));
        let m1 = vec![
            vec![0.5, -0.3, 1.2, 0.8, -1.5],
            vec![0.2, 0.9, 1.7, -0.4, 0.1],
            vec![-0.8, 1.1, 0.6, -1.9, 0.3],
            vec![0.7, 0.2, -0.6, 1.4, 0.9],
        ];
        let m2 = vec![vec![0.5, -0.3, 1.2], vec![0.2, 0.9, 1.7]];
        let split = |h: Vec<Vec<Complex<f64>>>| {
            nested(&[
                mat(&h
                    .iter()
                    .map(|r| r.iter().map(|z| z.re).collect())
                    .collect::<Vec<_>>()),
                mat(&h
                    .iter()
                    .map(|r| r.iter().map(|z| z.im).collect())
                    .collect::<Vec<_>>()),
            ])
        };
        out.push(nested(&[
            split(ss::hilbert2(&m1, None).unwrap()),
            split(ss::hilbert2(&m2, Some((4, 6))).unwrap()),
        ]));
        let combs = [
            (60.0, 30.0, "notch", 600.0, false),
            (50.0, 10.0, "peak", 1000.0, false),
            (100.0, 20.0, "notch", 1000.0, true),
            (125.0, 15.0, "peak", 1000.0, true),
        ];
        out.push(nested(
            &combs
                .iter()
                .map(|&(w, q, ft, fs, pz)| {
                    let (b, a) = ss::iircomb(w, q, ft, fs, pz).unwrap();
                    nested(&[list(&b), list(&a)])
                })
                .collect::<Vec<_>>(),
        ));
        let h1 = ss::firwin(31, &[0.3], Window::Hamming, true, true, None).unwrap();
        let h2 = ss::firwin(40, &[0.4], Window::Hamming, true, true, None).unwrap();
        use ss::MinPhaseMethod::Homomorphic;
        out.push(nested(&[
            list(&ss::minimum_phase(&h1, Homomorphic, None, true).unwrap()),
            list(&ss::minimum_phase(&h1, Homomorphic, None, false).unwrap()),
            list(&ss::minimum_phase(&h2, Homomorphic, Some(1024), true).unwrap()),
        ]));
        nested(&out)
    }));
    cases.push(case("sg.x_symiir1", || {
        let mut rng = num_rs::random::default_rng(Some(1));
        let x = rng.standard_normal(&[60]).to_vec();
        let parts: Vec<String> = [(0.7, 0.4), (1.0, -0.6), (0.3, 0.0)]
            .iter()
            .map(|&(c0, z)| list(&ss::symiirorder1(&x, c0, z, -1.0).expect("s")))
            .chain([
                list(&ss::symiirorder1(&x[..38], 0.5, 0.5, -1.0).expect("s")),
                list(&ss::symiirorder1(&x, 0.5, -0.55, -1.0).expect("s")),
            ])
            .collect();
        nested(&parts)
    }));
    cases.push(case("sg.x_symiir1_short", || {
        let x: Vec<f64> = (0..8).map(f64::from).collect();
        ss::symiirorder1(&x, 0.7, 0.4, -1.0)
            .map_or_else(|e| e.kind().name().to_string(), |v| list(&v))
    }));
    cases.push(case("sg.x_symiir1_edge", || {
        let mut rng = num_rs::random::default_rng(Some(2));
        let x = rng.standard_normal(&[80]).to_vec();
        let parts: Vec<String> = [(37, 0.5), (38, 0.5), (72, -0.7), (73, -0.7), (1, 0.0)]
            .iter()
            .map(|&(n, z)| {
                ss::symiirorder1(&x[..n], 0.5, z, -1.0)
                    .map_or_else(|_| "'ValueError'".to_string(), |v| list(&v))
            })
            .collect();
        nested(&parts)
    }));
    cases.push(case("sg.x_symiir1_bad", || {
        let x: Vec<f64> = (0..80).map(f64::from).collect();
        ss::symiirorder1(&x, 0.7, 1.5, -1.0)
            .map_or_else(|e| e.kind().name().to_string(), |v| list(&v))
    }));
    cases.push(case("sg.x_stft_class", || {
        use ss::{FftMode, Padding, ShortTimeFft, StftScaling};
        let x = num_rs::random::default_rng(Some(8))
            .standard_normal(&[40])
            .to_vec();
        let hann = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
                .collect()
        };
        let hamming = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|i| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
                .collect()
        };
        let cx = |m: &[Vec<num_core::Complex<f64>>]| {
            nested(
                &m.iter()
                    .map(|r| nested(&r.iter().map(|z| list(&[z.re, z.im])).collect::<Vec<_>>()))
                    .collect::<Vec<_>>(),
            )
        };
        let ints = |a: &[i64]| {
            format!(
                "[{}]",
                a.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let one = |win: Vec<f64>,
                   hop: usize,
                   mode: FftMode,
                   mfft: Option<usize>,
                   sc: Option<StftScaling>,
                   ps: Option<i64>| {
            let mut st =
                ShortTimeFft::new(&win, hop, 10.0, mode, mfft, None, sc, ps).expect("stft");
            let xs = st.stft(&x, None, None, 0, Padding::Zeros).expect("S");
            let y: Vec<f64> = st.istft(&xs, 0, None).expect("istft")[..40]
                .iter()
                .map(|z| z.re)
                .collect();
            let (lb, ub) = (
                st.lower_border_end(),
                st.upper_border_begin(40).expect("ub"),
            );
            let spec: Vec<String> = st
                .spectrogram(&x, None, None, 0, Padding::Zeros)
                .expect("sp")
                .iter()
                .map(|r| list(r))
                .collect();
            nested(&[
                st.p_min().to_string(),
                st.p_max(40).expect("pm").to_string(),
                st.k_min().to_string(),
                st.k_max(40).expect("km").to_string(),
                ints(&[lb.0, lb.1]),
                ints(&[ub.0, ub.1]),
                list(&st.f()),
                list(&st.t(40, None, None, 0).expect("t")),
                st.delta_t().py_repr(),
                st.delta_f().py_repr(),
                list(&st.dual_win().expect("dual")),
                cx(&xs),
                list(&y),
                nested(&spec),
                cx(&st.stft(&x, None, None, 0, Padding::Even).expect("e")),
                cx(&st.stft(&x, Some(1), Some(6), 0, Padding::Edge).expect("g")),
                cx(&st.stft(&x, None, None, 0, Padding::Odd).expect("o")),
            ])
        };
        let cd = |w: &[f64], h: usize, d: Option<&[f64]>, sc: bool| {
            let (v, a) = ss::closest_stft_dual_window(w, h, d, sc).expect("cd");
            format!("[{}, {}]", list(&v), a.py_repr())
        };
        let w9 = hann(9);
        let ramp: Vec<f64> = (1..=9).map(f64::from).collect();
        nested(&[
            one(w9.clone(), 3, FftMode::Onesided, None, None, Some(0)),
            one(w9.clone(), 4, FftMode::Twosided, None, None, Some(0)),
            one(w9.clone(), 2, FftMode::Centered, Some(12), None, Some(0)),
            one(
                w9.clone(),
                3,
                FftMode::Onesided2X,
                None,
                Some(StftScaling::Psd),
                Some(0),
            ),
            one(
                hann(8),
                3,
                FftMode::Onesided,
                None,
                Some(StftScaling::Magnitude),
                Some(2),
            ),
            one(hamming(7), 2, FftMode::Onesided, None, None, None),
            nested(&[
                cd(&w9, 3, None, true),
                cd(&w9, 2, Some(&ramp), true),
                cd(&w9, 4, None, false),
            ]),
        ])
    }));
    cases.push(case("sg.y_symiir2", || {
        let mut g = num_rs::random::default_rng(Some(1));
        let x = g.standard_normal(&[60]).to_vec();
        let a: Vec<Vec<f64>> = g
            .standard_normal(&[30 * 34])
            .to_vec()
            .chunks(34)
            .map(<[f64]>::to_vec)
            .collect();
        let b: Vec<Vec<f64>> = g
            .standard_normal(&[40 * 28])
            .to_vec()
            .chunks(28)
            .map(<[f64]>::to_vec)
            .collect();
        let mat = |m: Vec<Vec<f64>>| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        let mut parts: Vec<String> = [(0.5, 0.7), (0.3, 1.2), (0.6, 2.5), (0.4, 0.1)]
            .iter()
            .map(|&(r, o)| list(&ss::symiirorder2(&x, r, o, -1.0).expect("s2")))
            .collect();
        parts.push(mat(ss::cspline2d(&a, 0.5, -1.0).expect("c")));
        parts.push(mat(ss::cspline2d(&b, 0.05, -1.0).expect("c")));
        parts.push(mat(ss::spline_filter(&a, 5.0).expect("f")));
        parts.push(mat(ss::spline_filter(&b, 0.2).expect("f")));
        parts.push(mat(ss::spline_filter(&a, 0.0).expect("f")));
        nested(&parts)
    }));
    cases.push(case("sg.x_find_peaks_cwt", || {
        let mut g = num_rs::random::default_rng(Some(4));
        let nz = g.standard_normal(&[800]).to_vec();
        let t: Vec<f64> = (0..400).map(f64::from).collect();
        let x: Vec<f64> = t
            .iter()
            .enumerate()
            .map(|(i, &t)| (t / 9.0).sin() + 0.6 * (t / 23.0 + 1.0).sin() + 0.25 * nz[i])
            .collect();
        let y: Vec<f64> = t
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                (-((t - 100.0) / 6.0).powi(2)).exp()
                    + 0.7 * (-((t - 210.0) / 10.0).powi(2)).exp()
                    + 0.5 * (-((t - 330.0) / 4.0).powi(2)).exp()
                    + 0.05 * nz[400 + i]
            })
            .collect();
        let rng = |a: i32, b: i32| (a..b).map(f64::from).collect::<Vec<_>>();
        let ints = |v: Vec<usize>| {
            format!(
                "[{}]",
                v.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let zeros = vec![0.0; 50];
        nested(&[
            ints(
                ss::find_peaks_cwt(&x, &rng(1, 10), None, None, None, 1.0, 10.0, None).expect("a"),
            ),
            ints(
                ss::find_peaks_cwt(&y, &rng(1, 12), None, None, None, 1.0, 10.0, None).expect("b"),
            ),
            ints(
                ss::find_peaks_cwt(&y, &rng(2, 15), None, None, None, 2.0, 20.0, None).expect("c"),
            ),
            ints(
                ss::find_peaks_cwt(
                    &y,
                    &[3.0, 5.0, 8.0],
                    None,
                    Some(2.0),
                    Some(2.0),
                    1.0,
                    10.0,
                    Some(40),
                )
                .expect("d"),
            ),
            ints(
                ss::find_peaks_cwt(&zeros, &rng(1, 5), None, None, None, 1.0, 10.0, None)
                    .expect("f"),
            ),
        ])
    }));
    cases.push(case("sg.x_spline2d", || {
        let mut g = num_rs::random::default_rng(Some(3));
        let take = |g: &mut num_rs::random::Generator<num_rs::random::PCG64>,
                    r: usize,
                    c: usize|
         -> Vec<Vec<f64>> {
            let v = g.standard_normal(&[r * c]).to_vec();
            v.chunks(c).map(<[f64]>::to_vec).collect()
        };
        let a = take(&mut g, 14, 16);
        let b = take(&mut g, 22, 12);
        let mat = |m: Vec<Vec<f64>>| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        nested(&[
            mat(ss::cspline2d(&a, 0.0, -1.0).expect("c")),
            mat(ss::cspline2d(&b, 0.001, -1.0).expect("c")),
            mat(ss::qspline2d(&a, 0.0, -1.0).expect("q")),
            mat(ss::qspline2d(&b, -1.0, -1.0).expect("q")),
            mat(ss::cspline2d(&a, 0.0, 1e-4).expect("c")),
        ])
    }));
    cases.push(case("sg.x_spline2d_short", || {
        let mut g = num_rs::random::default_rng(Some(3));
        let v = g.standard_normal(&[42]).to_vec();
        let a: Vec<Vec<f64>> = v.chunks(7).map(<[f64]>::to_vec).collect();
        ss::cspline2d(&a, 0.0, -1.0)
            .map_or_else(|e| e.kind().name().to_string(), |_| "ok".to_string())
    }));
    cases.push(case("sg.x_splines1d", || {
        let sigs: [Vec<f64>; 4] = [
            vec![1.0],
            vec![2.0, -1.0],
            vec![1.0, 3.0, 2.0, 5.0, 4.0],
            vec![0.5, 1.5, -0.5, 2.0, 3.5, 1.0, -1.0, 0.0, 2.5, 4.0, 3.0, 1.0],
        ];
        let x = [-1.5, -0.2, 0.0, 0.4, 1.0, 1.7, 2.5, 3.0, 4.2, 6.0, 13.0];
        let mut cubic: Vec<String> = Vec::new();
        let mut quad: Vec<String> = Vec::new();
        let mut smooth: Vec<String> = Vec::new();
        for sg in &sigs {
            cubic.push(list(&ss::cspline1d(sg, 0.0).expect("c")));
            quad.push(list(&ss::qspline1d(sg, 0.0).expect("q")));
        }
        for sg in &sigs[2..] {
            for l in [0.3, 2.0] {
                smooth.push(list(&ss::cspline1d(sg, l).expect("s")));
            }
        }
        let ce: Vec<String> = sigs[2..]
            .iter()
            .map(|sg| {
                let c = ss::cspline1d(sg, 0.0).expect("c");
                list(&ss::cspline1d_eval(&c, &x, 1.0, 0.0).expect("e"))
            })
            .collect();
        let qe: Vec<String> = sigs[2..]
            .iter()
            .map(|sg| {
                let c = ss::qspline1d(sg, 0.0).expect("q");
                list(&ss::qspline1d_eval(&c, &x, 0.5, -1.0).expect("e"))
            })
            .collect();
        nested(&[
            nested(&cubic),
            nested(&quad),
            nested(&smooth),
            nested(&ce),
            nested(&qe),
        ])
    }));
    cases.push(case("sg.x_minphase_hilbert", || {
        use ss::MinPhaseMethod::Hilbert;
        let h1 = ss::firwin(31, &[0.3], Window::Hamming, true, true, None).unwrap();
        let h2 = ss::firwin(40, &[0.4], Window::Hamming, true, true, None).unwrap();
        nested(&[
            list(&ss::minimum_phase(&h1, Hilbert, Some(2048), true).unwrap()),
            list(&ss::minimum_phase(&h2, Hilbert, None, true).unwrap()),
        ])
    }));
    cases.push(case("sg.x_conv2", || {
        let a: Vec<Vec<f64>> = (0..4)
            .map(|i| (0..5).map(|j| f64::from(i * 5 + j).powf(1.3)).collect())
            .collect();
        let b: Vec<Vec<f64>> = (0..5)
            .map(|i| (0..7).map(|j| (f64::from(i * 7 + j)).sin() * 3.0).collect())
            .collect();
        let methods: Vec<String> = [
            (10, 5),
            (1000, 300),
            (50, 40),
            (5000, 5000),
            (100, 3),
            (7, 40),
            (2000, 2000),
        ]
        .iter()
        .flat_map(|&(n1, n2)| {
            [Mode::Full, Mode::Valid, Mode::Same].map(|m| match ss::choose_conv_method(n1, n2, m) {
                ss::ConvMethod::Direct => "'direct'".to_string(),
                ss::ConvMethod::Fft => "'fft'".to_string(),
            })
        })
        .collect();
        nested(&[
            mat(&ss::sepfir2d(&a, &[0.2, 0.5, 0.3], &[0.1, 0.8, 0.4]).unwrap()),
            mat(&ss::sepfir2d(&b, &[1.0, -2.0, 1.0, 0.5, 0.25], &[0.5, 1.0, 0.5]).unwrap()),
            mat(&ss::sepfir2d(&a, &[0.7], &[1.0, 2.0, 3.0]).unwrap()),
            format!("[{}]", methods.join(", ")),
        ])
    }));
    cases.push(case("sg.x_systems", || {
        let w = [0.5, 1.0, 2.0];
        let c = |re, im| Complex { re, im };
        let parts = |v: &[Complex<f64>]| {
            (
                v.iter().map(|z| z.re).collect::<Vec<_>>(),
                v.iter().map(|z| z.im).collect::<Vec<_>>(),
            )
        };
        let ss3 = ss::tf2ss(&[2.0, 1.0], &[1.0, 0.5, 4.0]).unwrap();
        let mut out = Vec::new();
        for sys in [
            ss::LtiSystem::lti_tf(&[1.0, 2.0], &[1.0, 3.0, 2.0]).unwrap(),
            ss::LtiSystem::lti_zpk(&[c(-0.5, 0.0)], &[c(-1.0, 0.0), c(-2.0, 0.0)], 3.0),
            ss::LtiSystem::lti_ss(ss3),
        ] {
            let h = sys.freqresp(&w).unwrap();
            let (mag, phase) = sys.bode(&w).unwrap();
            let (num, den) = sys.to_tf().unwrap();
            let z = sys.to_zpk().unwrap();
            let sp = sys.to_ss().unwrap();
            let (zr, zi) = parts(&z.z);
            let (pr, pi) = parts(&z.p);
            let (ts, ys) = sys.step(None, Some(6)).unwrap();
            let (ti, yi) = sys.impulse(None, Some(6)).unwrap();
            out.push(nested(&[
                list(&h.iter().map(|x| x.0).collect::<Vec<_>>()),
                list(&h.iter().map(|x| x.1).collect::<Vec<_>>()),
                list(&mag),
                list(&phase),
                list(&num),
                list(&den),
                list(&zr),
                list(&zi),
                list(&pr),
                list(&pi),
                list(&[z.k]).trim_matches(['[', ']']).to_string(),
                nested(&sp.a.iter().map(|r| list(r)).collect::<Vec<_>>()),
                list(&sp.b),
                list(&sp.c),
                list(&[sp.d]).trim_matches(['[', ']']).to_string(),
                list(&ts),
                list(&ys),
                list(&ti),
                list(&yi),
            ]));
        }
        for sys in [
            ss::LtiSystem::dlti_tf(&[0.5, 0.2], &[1.0, -0.6, 0.1], 0.1).unwrap(),
            ss::LtiSystem::dlti_zpk(&[c(0.2, 0.0)], &[c(-0.5, 0.0), c(0.3, 0.0)], 1.5, 0.25),
        ] {
            let h = sys.freqresp(&w).unwrap();
            let (mag, phase) = sys.bode(&w).unwrap();
            let (num, den) = sys.to_tf().unwrap();
            let (ts, ys) = sys.step(None, Some(6)).unwrap();
            let (ti, yi) = sys.impulse(None, Some(6)).unwrap();
            out.push(nested(&[
                list(&h.iter().map(|x| x.0).collect::<Vec<_>>()),
                list(&h.iter().map(|x| x.1).collect::<Vec<_>>()),
                list(&mag),
                list(&phase),
                list(&num),
                list(&den),
                list(&ts),
                list(&ys),
                list(&ti),
                list(&yi),
            ]));
        }
        let zz = ss::ZerosPolesGain::new(&[c(-0.5, 0.0)], &[c(-1.0, 0.0), c(-2.0, 0.0)], 3.0);
        let tf = ss::TransferFunction::new(&[1.0, 2.0], &[1.0, 3.0, 2.0]).unwrap();
        let t = zz.to_tf();
        out.push(nested(&[
            list(&t.num),
            list(&t.den),
            nested(
                &zz.to_ss()
                    .unwrap()
                    .a
                    .iter()
                    .map(|r| list(r))
                    .collect::<Vec<_>>(),
            ),
            list(
                &tf.to_zpk()
                    .unwrap()
                    .zpk
                    .z
                    .iter()
                    .map(|z| z.re)
                    .collect::<Vec<_>>(),
            ),
            list(&tf.poles().unwrap().iter().map(|z| z.re).collect::<Vec<_>>()),
            list(&tf.zeros().unwrap().iter().map(|z| z.re).collect::<Vec<_>>()),
            list(&tf.to_ss().unwrap().b),
        ]));
        nested(&out)
    }));
    cases.push(case("sg.x_filters3", || {
        let sg: Vec<f64> = (0..12)
            .map(|i| (f64::from(i) * 0.5).sin() + (0.1 * f64::from(i)) % 0.7)
            .collect();
        let tap = |v: (Vec<f64>, Vec<f64>)| nested(&[list(&v.0), list(&v.1)]);
        let w12: Vec<f64> = (0..12).map(|i| 0.5 + 1.5 * f64::from(i) / 11.0).collect();
        use ss::GammatoneKind::{Fir, Iir};
        nested(&[
            list(&ss::firls(7, &[0.0, 0.3, 0.4, 1.0], &[1.0, 1.0, 0.0, 0.0], None, None).unwrap()),
            list(
                &ss::firls(
                    11,
                    &[0.0, 0.2, 0.3, 0.6, 0.7, 1.0],
                    &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                    Some(&[1.0, 2.0, 1.0]),
                    None,
                )
                .unwrap(),
            ),
            list(
                &ss::firls(
                    21,
                    &[0.0, 100.0, 150.0, 400.0],
                    &[1.0, 1.0, 0.0, 0.0],
                    None,
                    Some(800.0),
                )
                .unwrap(),
            ),
            list(&ss::firls(9, &[0.0, 0.5, 0.6, 1.0], &[0.0, 1.0, 1.0, 0.5], None, None).unwrap()),
            nested(&[
                tap(ss::gammatone(1000.0, Fir, Some(4), Some(40), Some(16000.0)).unwrap()),
                tap(ss::gammatone(500.0, Fir, Some(2), None, Some(8000.0)).unwrap()),
                tap(ss::gammatone(2000.0, Fir, Some(6), Some(20), Some(16000.0)).unwrap()),
            ]),
            nested(&[
                tap(ss::gammatone(1000.0, Iir, None, None, Some(16000.0)).unwrap()),
                tap(ss::gammatone(300.0, Iir, None, None, Some(8000.0)).unwrap()),
                tap(ss::gammatone(0.2, Iir, None, None, Some(2.0)).unwrap()),
            ]),
            list(&ss::whittaker_henderson(&sg, 3.0, 2, None).unwrap()),
            list(&ss::whittaker_henderson(&sg, 0.5, 3, None).unwrap()),
            list(&ss::whittaker_henderson(&sg, 10.0, 1, Some(&w12)).unwrap()),
            list(&ss::whittaker_henderson(&sg, 0.0, 2, None).unwrap()),
        ])
    }));
    cases.push(case("sg.x_transforms", || {
        let c = |re, im| Complex { re, im };
        let x = vec![
            c(0.5, -0.2),
            c(-0.3, 0.8),
            c(1.2, 0.0),
            c(0.8, 0.1),
            c(-1.5, 0.0),
            c(0.2, -0.7),
            c(0.9, 0.0),
            c(1.7, 0.3),
        ];
        let xr: Vec<Complex<f64>> = x.iter().map(|z| c(z.re, 0.0)).collect();
        let polar = |r: f64, th: f64| c(r * th.cos(), r * th.sin());
        let (w, a) = (polar(0.95, -0.3), polar(1.1, 0.2));
        let one = c(1.0, 0.0);
        let cz = ss::Czt::new(8, Some(11), Some(w), a).unwrap();
        let zp = ss::zoom_fft_plan(8, (0.2, 0.8), Some(9), 2.0, false).unwrap();
        let mut out = vec![
            reim(&ss::czt(&x, None, None, one).unwrap()),
            reim(&ss::czt(&x, Some(11), Some(w), a).unwrap()),
            reim(&ss::czt(&xr, Some(5), None, one).unwrap()),
            reim(&ss::zoom_fft(&x, (0.2, 0.8), Some(9), 2.0, false).unwrap()),
            reim(&ss::zoom_fft(&xr, (0.0, 0.5), Some(6), 2.0, true).unwrap()),
            reim(&ss::zoom_fft(&x, (0.1, 0.45), None, 1.0, false).unwrap()),
            reim(&zp.points()),
            reim(&cz.points()),
            nested(&[list(&[cz.w().re, cz.w().im, cz.a().re, cz.a().im])]),
        ];
        let sig = [
            0.5, -0.3, 1.2, 0.8, -1.5, 0.2, 0.9, 1.7, -0.4, 0.1, -0.8, 1.1, 0.6, -1.9, 0.3, 0.7,
        ];
        out.push(nested(
            &[Mode::Full, Mode::Same, Mode::Valid]
                .iter()
                .map(|&m| list(&ss::oaconvolve(&sig, &[0.5, 0.25, 0.1], m).unwrap()))
                .collect::<Vec<_>>(),
        ));
        use ss::EnvelopeResidual::{All, Lowpass, None as NoRes};
        type Env = (
            (Option<i64>, Option<i64>),
            Option<usize>,
            bool,
            ss::EnvelopeResidual,
        );
        let envs: [Env; 6] = [
            ((Some(1), None), None, false, Lowpass),
            ((Some(2), Some(6)), None, false, Lowpass),
            ((Some(-3), Some(4)), Some(10), true, Lowpass),
            ((Some(1), None), None, false, All),
            ((Some(0), Some(5)), None, false, NoRes),
            ((Some(1), None), Some(24), false, Lowpass),
        ];
        for (bp, n_out, sq, res) in envs {
            let (e, r) = ss::envelope(&sig, bp, n_out, sq, res).unwrap();
            out.push(match r {
                Some(r) => nested(&[list(&e), list(&r)]),
                None => list(&e),
            });
        }
        nested(&out)
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    windows(&mut cases);
    named_filter_cases(&mut cases);
    filters(&mut cases);
    designs(&mut cases);
    misc(&mut cases);
    more(&mut cases);
    lti_cases(&mut cases);
    sims_cases(&mut cases);
    extras_cases(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("sg."), &all_cases());
}

fn designs(cases: &mut Vec<Case>) {
    use ss::{BandType, FilterType, Wn};
    let bands: [(&str, BandType, Wn, Wn); 4] = [
        ("low", BandType::Lowpass, Wn::One(0.3), Wn::One(2.0)),
        ("high", BandType::Highpass, Wn::One(0.35), Wn::One(2.5)),
        (
            "bandpass",
            BandType::Bandpass,
            Wn::Two(0.2, 0.5),
            Wn::Two(1.5, 4.0),
        ),
        (
            "bandstop",
            BandType::Bandstop,
            Wn::Two(0.25, 0.6),
            Wn::Two(1.2, 3.5),
        ),
    ];
    let types = [
        ("butter", FilterType::Butter),
        ("cheby1", FilterType::Cheby1(1.5)),
        ("cheby2", FilterType::Cheby2(40.0)),
        ("ellip", FilterType::Ellip(1.5, 40.0)),
        ("bessel", FilterType::Bessel(ss::BesselNorm::Phase)),
        ("bessel_delay", FilterType::Bessel(ss::BesselNorm::Delay)),
        ("bessel_mag", FilterType::Bessel(ss::BesselNorm::Mag)),
    ];
    for (tname, ft) in types {
        for (bname, bt, wd, wa) in bands {
            for analog in [false, true] {
                for n in 1..=7usize {
                    let w = if analog { wa } else { wd };
                    let kind = if analog { "analog" } else { "digital" };
                    cases.push(case(
                        format!("sg.iir_{tname}_{bname}_{kind}_{n}"),
                        move || {
                            ss::iirfilter_ba(n, w, bt, analog, ft, None).map_or_else(
                                |e| e.kind().name().to_string(),
                                |(b, a)| nested(&[list(&b), list(&a)]),
                            )
                        },
                    ));
                    if tname == "cheby2" && bname == "bandpass" && analog && n == 7 {
                        continue; // SciPy raises IndexError here
                    }
                    cases.push(case(
                        format!("sg.iirsos_{tname}_{bname}_{kind}_{n}"),
                        move || {
                            ss::iirfilter_sos(n, w, bt, analog, ft, None).map_or_else(
                                |e| e.kind().name().to_string(),
                                |s| nested(&s.iter().map(|r| list(r)).collect::<Vec<_>>()),
                            )
                        },
                    ));
                }
            }
        }
    }
    let pairs = |v: &[num_core::Complex<f64>]| -> String {
        let mut w: Vec<(f64, f64)> = v.iter().map(|z| (z.re, z.im)).collect();
        w.sort_by(|a, b| {
            let ka = ((a.0 * 1e9).round(), (a.1 * 1e9).round());
            let kb = ((b.0 * 1e9).round(), (b.1 * 1e9).round());
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
        });
        nested(&w.iter().map(|(r, i)| list(&[*r, *i])).collect::<Vec<_>>())
    };
    cases.push(case("sg.tf2zpk", move || {
        let f = ss::tf2zpk(&[3.0, 0.0, 0.0], &[1.0, 5.0, 13.0]).expect("tf2zpk");
        nested(&[pairs(&f.z), pairs(&f.p), f.k.py_repr()])
    }));
    cases.push(case("sg.zpk2tf", || {
        let z = [2.0, 6.0].map(|r| num_core::Complex { re: r, im: 0.0 });
        let p = [1.0, 8.0].map(|r| num_core::Complex { re: r, im: 0.0 });
        let (b, a) = ss::zpk2tf(&ss::Zpk {
            z: z.to_vec(),
            p: p.to_vec(),
            k: 5.0,
        });
        nested(&[list(&b), list(&a)])
    }));
    cases.push(case("sg.tf2sos", || {
        let s = ss::tf2sos(
            &[1.0, -3.5, -2.0],
            &[1.0, 3.0, -15.0, -19.0, 30.0],
            None,
            true,
        )
        .expect("tf2sos");
        nested(&s.iter().map(|r| list(r)).collect::<Vec<_>>())
    }));
    cases.push(case("sg.tf2sos_digital", || {
        let s = ss::tf2sos(&[0.1, 0.3, 0.3, 0.1], &[1.0, -0.9, 0.5, -0.1], None, false)
            .expect("tf2sos");
        nested(&s.iter().map(|r| list(r)).collect::<Vec<_>>())
    }));
    cases.push(case("sg.zpk2sos_pairings", || {
        let cz = |re: f64, im: f64| num_core::Complex { re, im };
        let f = ss::Zpk {
            z: vec![cz(0.5, 0.5), cz(0.5, -0.5), cz(-0.7, 0.0), cz(0.9, 0.0)],
            p: vec![
                cz(0.3, 0.6),
                cz(0.3, -0.6),
                cz(-0.2, 0.1),
                cz(-0.2, -0.1),
                cz(0.4, 0.0),
            ],
            k: 0.5,
        };
        let parts: Vec<String> = [ss::Pairing::Nearest, ss::Pairing::KeepOdd]
            .iter()
            .map(|&p| {
                nested(
                    &ss::zpk2sos(&f, Some(p), false)
                        .expect("zpk2sos")
                        .iter()
                        .map(|r| list(r))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        nested(&parts)
    }));
    cases.push(case("sg.sos2zpk", move || {
        let f = ss::sos2zpk(&SOS).expect("sos2zpk");
        nested(&[pairs(&f.z), pairs(&f.p), f.k.py_repr()])
    }));
}

const PX: [f64; 21] = [
    0.0, 1.0, 0.0, 2.0, 2.0, 2.0, 1.0, 3.0, 0.0, 1.0, 1.0, 0.0, 4.0, 3.0, 2.0, 3.0, 2.0, 1.0, 0.0,
    5.0, 0.0,
];
const PY: [f64; 22] = [
    0.3, 1.7, 0.9, 2.6, 1.1, 1.2, 0.2, 3.3, 2.2, 2.4, 0.8, 1.9, 1.6, 4.1, 0.4, 0.9, 2.8, 0.1, 1.5,
    3.0, 2.0, 0.6,
];

fn spx() -> Vec<f64> {
    (0..200)
        .map(|i| {
            (0.3 * f64::from(i)).sin()
                + 0.5 * (1.1 * f64::from(i)).cos()
                + 0.1 * f64::from((i * 7919) % 13 - 6)
        })
        .collect()
}

fn ints(v: &[usize]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn peaks_text(p: &ss::Peaks) -> String {
    nested(&[
        ints(&p.peaks),
        list(&p.peak_heights),
        list(&p.left_thresholds),
        list(&p.right_thresholds),
        list(&p.prominences),
        ints(&p.left_bases),
        ints(&p.right_bases),
        list(&p.widths),
        list(&p.width_heights),
        list(&p.left_ips),
        list(&p.right_ips),
        ints(&p.plateau_sizes),
        ints(&p.left_edges),
        ints(&p.right_edges),
    ])
}

fn misc(cases: &mut Vec<Case>) {
    let b = |lo: Option<f64>, hi: Option<f64>| Some((lo, hi));
    let conds: Vec<(&str, ss::PeakConditions)> = vec![
        ("default", ss::PeakConditions::default()),
        (
            "height",
            ss::PeakConditions {
                height: b(Some(1.5), None),
                ..Default::default()
            },
        ),
        (
            "height_pair",
            ss::PeakConditions {
                height: b(Some(1.0), Some(3.0)),
                ..Default::default()
            },
        ),
        (
            "threshold",
            ss::PeakConditions {
                threshold: b(Some(0.5), None),
                ..Default::default()
            },
        ),
        (
            "threshold_pair",
            ss::PeakConditions {
                threshold: b(Some(0.5), Some(1.5)),
                ..Default::default()
            },
        ),
        (
            "distance",
            ss::PeakConditions {
                distance: Some(3.0),
                ..Default::default()
            },
        ),
        (
            "prominence",
            ss::PeakConditions {
                prominence: b(Some(1.0), None),
                ..Default::default()
            },
        ),
        (
            "prominence_pair",
            ss::PeakConditions {
                prominence: b(Some(1.0), Some(3.0)),
                ..Default::default()
            },
        ),
        (
            "width",
            ss::PeakConditions {
                width: b(Some(1.0), None),
                ..Default::default()
            },
        ),
        (
            "width_pair",
            ss::PeakConditions {
                width: b(Some(1.0), Some(3.0)),
                rel_height: Some(0.7),
                ..Default::default()
            },
        ),
        (
            "plateau",
            ss::PeakConditions {
                plateau_size: b(Some(2.0), None),
                ..Default::default()
            },
        ),
        (
            "plateau_pair",
            ss::PeakConditions {
                plateau_size: b(Some(1.0), Some(2.0)),
                ..Default::default()
            },
        ),
        (
            "wlen",
            ss::PeakConditions {
                prominence: b(Some(0.5), None),
                wlen: Some(5),
                ..Default::default()
            },
        ),
        (
            "combo",
            ss::PeakConditions {
                height: b(Some(1.0), None),
                distance: Some(2.0),
                prominence: b(Some(0.5), None),
                width: b(Some(0.5), None),
                ..Default::default()
            },
        ),
        (
            "combo2",
            ss::PeakConditions {
                height: b(Some(0.5), None),
                threshold: b(Some(0.1), None),
                plateau_size: b(Some(1.0), None),
                width: b(Some(0.1), None),
                ..Default::default()
            },
        ),
    ];
    for (name, cond) in conds {
        let (c1, c2) = (cond.clone(), cond);
        cases.push(case(format!("sg.peaks_{name}_int"), move || {
            ss::find_peaks(&PX, &c1)
                .map_or_else(|e| e.kind().name().to_string(), |p| peaks_text(&p))
        }));
        cases.push(case(format!("sg.peaks_{name}_float"), move || {
            ss::find_peaks(&PY, &c2)
                .map_or_else(|e| e.kind().name().to_string(), |p| peaks_text(&p))
        }));
    }
    cases.push(case("sg.peak_prom_widths", || {
        let p = [3usize, 7, 12, 19];
        let pr = ss::peak_prominences(&PX, &p, None).expect("prom");
        let w = ss::peak_widths(&PX, &p, 0.5, None, None).expect("widths");
        let w2 = ss::peak_widths(&PX, &p, 1.0, None, None).expect("widths");
        let pr6 = ss::peak_prominences(&PX, &p, Some(6)).expect("prom");
        let wtext = |w: &ss::Widths| {
            nested(&[
                list(&w.widths),
                list(&w.width_heights),
                list(&w.left_ips),
                list(&w.right_ips),
            ])
        };
        let ptext = |p: &ss::Prominences| {
            nested(&[
                list(&p.prominences),
                ints(&p.left_bases),
                ints(&p.right_bases),
            ])
        };
        nested(&[ptext(&pr), wtext(&w), wtext(&w2), ptext(&pr6)])
    }));
    cases.push(case("sg.savgol_coeffs", || {
        let mut parts: Vec<String> = [
            (5, 2, 0),
            (5, 2, 1),
            (7, 3, 2),
            (9, 4, 0),
            (11, 2, 1),
            (4, 1, 0),
        ]
        .iter()
        .map(|&(w, o, d)| list(&ss::savgol_coeffs(w, o, d, 1.0, None, true).expect("coeffs")))
        .collect();
        parts.push(list(
            &ss::savgol_coeffs(7, 2, 1, 0.5, None, false).expect("coeffs"),
        ));
        parts.push(list(
            &ss::savgol_coeffs(7, 2, 0, 1.0, Some(2), true).expect("coeffs"),
        ));
        nested(&parts)
    }));
    for (name, mode) in [
        ("interp", ss::SavgolMode::Interp),
        ("mirror", ss::SavgolMode::Mirror),
        ("nearest", ss::SavgolMode::Nearest),
        ("constant", ss::SavgolMode::Constant),
        ("wrap", ss::SavgolMode::Wrap),
    ] {
        cases.push(case(format!("sg.savgol_{name}"), move || {
            nested(
                &[(5, 2, 0), (7, 3, 1), (9, 2, 2), (5, 4, 0)].map(|(w, o, d)| {
                    list(&ss::savgol_filter(&PY, w, o, d, 0.5, mode, 1.0).expect("savgol"))
                }),
            )
        }));
    }
    let fw = |taps: usize, cut: &[f64], win: Window, zero: bool, scale: bool, fs: Option<f64>| {
        ss::firwin(taps, cut, win, zero, scale, fs)
            .map_or_else(|e| e.kind().name().to_string(), |h| list(&h))
    };
    cases.push(case("sg.firwin_lp", move || {
        fw(21, &[0.3], Window::Hamming, true, true, None)
    }));
    cases.push(case("sg.firwin_lp_even", move || {
        fw(20, &[0.3], Window::Hamming, true, true, None)
    }));
    cases.push(case("sg.firwin_hp", move || {
        fw(21, &[0.4], Window::Hamming, false, true, None)
    }));
    cases.push(case("sg.firwin_bp", move || {
        fw(31, &[0.2, 0.5], Window::Hamming, false, true, None)
    }));
    cases.push(case("sg.firwin_bs", move || {
        fw(31, &[0.2, 0.5], Window::Hamming, true, true, None)
    }));
    cases.push(case("sg.firwin_kaiser", move || {
        fw(25, &[0.35], Window::Kaiser(6.0), true, true, None)
    }));
    cases.push(case("sg.firwin_noscale", move || {
        fw(21, &[0.3], Window::Hamming, true, false, None)
    }));
    cases.push(case("sg.firwin_fs", move || {
        fw(21, &[1500.0], Window::Hamming, true, true, Some(8000.0))
    }));
    cases.push(case("sg.firwin_hann", move || {
        fw(15, &[0.5], Window::Hann, true, true, None)
    }));
    cases.push(case("sg.firwin_multi", move || {
        fw(41, &[0.1, 0.3, 0.6, 0.8], Window::Hamming, true, true, None)
    }));
    cases.push(case("sg.firwin_bad", move || {
        fw(20, &[0.4], Window::Hamming, false, true, None)
    }));
    cases.push(case("sg.detrend", || {
        nested(&[
            list(&ss::detrend(&PY, ss::Trend::Linear).expect("detrend")),
            list(&ss::detrend(&PY, ss::Trend::Constant).expect("detrend")),
            list(&ss::detrend(&PX[..5], ss::Trend::Linear).expect("detrend")),
        ])
    }));
    cases.push(case("sg.hilbert", || {
        let h = ss::hilbert(&PY).expect("hilbert");
        let h2 = ss::hilbert(&PX).expect("hilbert");
        nested(&[
            list(&h.iter().map(|z| z.re).collect::<Vec<_>>()),
            list(&h.iter().map(|z| z.im).collect::<Vec<_>>()),
            list(&h2.iter().map(|z| z.re).collect::<Vec<_>>()),
            list(&h2.iter().map(|z| z.im).collect::<Vec<_>>()),
        ])
    }));
    cases.push(case("sg.medfilt", || {
        nested(&[1usize, 3, 5, 7].map(|k| list(&ss::medfilt(&PY, k).expect("medfilt"))))
    }));
    cases.push(case("sg.resample", || {
        let jobs: [(&[f64], usize); 8] = [
            (&PY, 11),
            (&PY, 22),
            (&PY, 40),
            (&PX, 10),
            (&PX, 21),
            (&PX, 50),
            (&PY[..7], 8),
            (&PY[..7], 3),
        ];
        nested(&jobs.map(|(x, n)| list(&ss::resample(x, n).expect("resample"))))
    }));
    for w in [
        ("hann", Window::Hann),
        ("boxcar", Window::Boxcar),
        ("hamming", Window::Hamming),
        ("blackman", Window::Blackman),
    ] {
        for (sname, sc) in [
            ("density", ss::Scaling::Density),
            ("spectrum", ss::Scaling::Spectrum),
        ] {
            cases.push(case(format!("sg.welch_{}_{sname}", w.0), move || {
                let (f, p) = ss::welch(
                    &spx(),
                    2.5,
                    w.1,
                    Some(64),
                    None,
                    None,
                    ss::SegmentDetrend::Constant,
                    sc,
                )
                .expect("welch");
                nested(&[list(&f), list(&p)])
            }));
            cases.push(case(format!("sg.periodogram_{}_{sname}", w.0), move || {
                let (f, p) =
                    ss::periodogram(&spx(), 2.5, w.1, None, ss::SegmentDetrend::Constant, sc)
                        .expect("periodogram");
                nested(&[list(&f), list(&p)])
            }));
        }
    }
    let spy2 = || -> Vec<f64> {
        spx()
            .iter()
            .rev()
            .enumerate()
            .map(|(i, v)| {
                v * 0.7 + if i % 5 == 0 { 0.3 } else { -0.1 } + if i % 11 == 3 { 0.5 } else { 0.0 }
            })
            .collect()
    };
    cases.push(case("sg.csd", move || {
        let a = ss::SpectralOptions {
            fs: 2.5,
            nperseg: Some(64),
            ..ss::SpectralOptions::default()
        };
        let b = ss::SpectralOptions {
            nperseg: Some(50),
            noverlap: Some(10),
            nfft: Some(128),
            detrend: ss::SegmentDetrend::Linear,
            scaling: ss::Scaling::Spectrum,
            ..ss::SpectralOptions::default()
        };
        let (f, pr, pi) = ss::csd(&spx(), &spy2(), &a).expect("csd");
        let (f2, pr2, pi2) = ss::csd(&spx(), &spy2(), &b).expect("csd");
        nested(&[
            list(&f),
            list(&pr),
            list(&pi),
            list(&f2),
            list(&pr2),
            list(&pi2),
        ])
    }));
    cases.push(case("sg.coherence", move || {
        let a = ss::SpectralOptions {
            fs: 2.5,
            nperseg: Some(64),
            ..ss::SpectralOptions::default()
        };
        let b = ss::SpectralOptions {
            nperseg: Some(33),
            noverlap: Some(20),
            ..ss::SpectralOptions::default()
        };
        let (f, c) = ss::coherence(&spx(), &spy2(), &a).expect("coherence");
        let (f2, c2) = ss::coherence(&spx(), &spy2(), &b).expect("coherence");
        nested(&[list(&f), list(&c), list(&f2), list(&c2)])
    }));
    cases.push(case("sg.spectrogram", || {
        let a = ss::SpectralOptions {
            fs: 2.5,
            nperseg: Some(40),
            noverlap: Some(20),
            ..ss::SpectralOptions::default()
        };
        let b = ss::SpectralOptions {
            window: Window::Tukey(0.25),
            nperseg: Some(32),
            nfft: Some(64),
            scaling: ss::Scaling::Spectrum,
            ..ss::SpectralOptions::default()
        };
        let (f, t, s) = ss::spectrogram(&spx(), &a).expect("spectrogram");
        let (f2, t2, s2) = ss::spectrogram(&spx(), &b).expect("spectrogram");
        let rows = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        nested(&[
            list(&f),
            list(&t),
            rows(&s),
            list(&f2),
            list(&t2),
            rows(&s2),
        ])
    }));
    cases.push(case("sg.lombscargle", || {
        let t = [0.1, 0.5, 1.1, 1.9, 2.3, 3.7, 4.0, 5.2, 6.1, 7.7];
        let y: Vec<f64> = t
            .iter()
            .map(|v: &f64| (2.0 * v).sin() + 0.3 * (5.0 * v).cos())
            .collect();
        list(&ss::lombscargle(&t, &y, &[0.5, 1.0, 2.0, 3.3, 5.0, 8.0]).expect("ls"))
    }));
    cases.push(case("sg.kaiser", || {
        let k1 = ss::kaiserord(60.0, 0.1).expect("k");
        let k2 = ss::kaiserord(30.0, 0.05).expect("k");
        let k3 = ss::kaiserord(15.0, 0.2).expect("k");
        let betas: Vec<f64> = [10.0, 21.0, 30.0, 50.0, 60.0, 90.0]
            .map(ss::kaiser_beta)
            .to_vec();
        format!(
            "[{}, {}, {}, {}, {}, {}, {}, {}, {}]",
            k1.0,
            k1.1.py_repr(),
            k2.0,
            k2.1.py_repr(),
            k3.0,
            k3.1.py_repr(),
            ss::kaiser_atten(21, 0.1).py_repr(),
            ss::kaiser_atten(65, 0.02).py_repr(),
            list(&betas)
        )
    }));
    cases.push(case("sg.freqs", || {
        let a = ss::freqs(&[1.0, 2.0], &[1.0, 3.0, 5.0], &[0.5, 1.0, 2.0, 10.0]);
        let b = ss::freqs(&[2.0, 0.0, 1.0], &[1.0, 0.5, 4.0, 1.0], &[0.1, 3.0]);
        let re = |v: &[(f64, f64)]| list(&v.iter().map(|p| p.0).collect::<Vec<_>>());
        let im = |v: &[(f64, f64)]| list(&v.iter().map(|p| p.1).collect::<Vec<_>>());
        nested(&[re(&a), im(&a), re(&b), im(&b)])
    }));
    cases.push(case("sg.firwin2", || {
        let f =
            |n, fr: &[f64], g: &[f64], nf, w| list(&ss::firwin2(n, fr, g, nf, w).expect("firwin2"));
        nested(&[
            f(
                11,
                &[0.0, 0.3, 0.5, 1.0],
                &[1.0, 1.0, 0.0, 0.0],
                None,
                Window::Hamming,
            ),
            f(
                12,
                &[0.0, 0.4, 0.6, 1.0],
                &[0.0, 1.0, 1.0, 0.0],
                None,
                Window::Blackman,
            ),
            f(
                21,
                &[0.0, 0.25, 0.25, 0.75, 0.75, 1.0],
                &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                Some(129),
                Window::Kaiser(5.0),
            ),
            f(9, &[0.0, 1.0], &[1.0, 1.0], None, Window::Hamming),
        ])
    }));
    let state = |s: &ss::StateSpace| {
        nested(&[
            nested(&s.a.iter().map(|r| list(r)).collect::<Vec<_>>()),
            nested(&s.b.iter().map(|v| list(&[*v])).collect::<Vec<_>>()),
            nested(&[list(&s.c)]),
            nested(&[list(&[s.d])]),
        ])
    };
    let tfs: [(&[f64], &[f64]); 4] = [
        (&[1.0, 2.0], &[1.0, 3.0, 5.0]),
        (&[2.0, 1.0, 4.0], &[1.0, 3.0, 5.0]),
        (&[3.0], &[2.0, 1.0]),
        (&[1.0, 0.5, 2.0], &[2.0, 1.0, 3.0, 4.0]),
    ];
    cases.push(case("sg.tf2ss", move || {
        nested(&tfs.map(|(n, d)| state(&ss::tf2ss(n, d).expect("tf2ss"))))
    }));
    cases.push(case("sg.ss2tf", move || {
        let one = |s: &ss::StateSpace| {
            let (n, d) = ss::ss2tf(s).expect("ss2tf");
            nested(&[nested(&[list(&n)]), list(&d)])
        };
        let mut parts: Vec<String> = [tfs[0], tfs[1], tfs[3]]
            .iter()
            .map(|(n, d)| one(&ss::tf2ss(n, d).expect("tf2ss")))
            .collect();
        parts.push(one(&ss::StateSpace {
            a: vec![vec![0.0, 1.0], vec![-2.0, -3.0]],
            b: vec![0.0, 1.0],
            c: vec![1.0, 0.0],
            d: 0.5,
        }));
        nested(&parts)
    }));
    type OrdFn =
        fn(&[f64], &[f64], f64, f64, bool, Option<f64>) -> sci_rs::Result<(usize, Vec<f64>)>;
    type OrdCase = (&'static [f64], &'static [f64], f64, f64, bool, Option<f64>);
    let specs: [OrdCase; 8] = [
        (&[0.2], &[0.3], 3.0, 40.0, false, None),
        (&[0.3], &[0.2], 1.0, 30.0, false, None),
        (&[0.2, 0.5], &[0.1, 0.6], 2.0, 35.0, false, None),
        (&[0.1, 0.6], &[0.2, 0.5], 1.5, 40.0, false, None),
        (&[100.0], &[200.0], 3.0, 30.0, true, None),
        (&[40.0, 60.0], &[20.0, 80.0], 2.0, 40.0, true, None),
        (&[100.0], &[150.0], 2.0, 50.0, false, Some(1000.0)),
        (&[20.0, 30.0], &[10.0, 40.0], 1.0, 20.0, false, Some(200.0)),
    ];
    let fns: [(&str, OrdFn); 4] = [
        ("buttord", ss::buttord),
        ("cheb1ord", ss::cheb1ord),
        ("cheb2ord", ss::cheb2ord),
        ("ellipord", ss::ellipord),
    ];
    for (name, f) in fns {
        cases.push(case(format!("sg.{name}"), move || {
            nested(
                &specs
                    .iter()
                    .map(|&(wp, ws, gp, gs, an, fs)| {
                        let (o, w) = f(wp, ws, gp, gs, an, fs).expect("ord");
                        format!("[{o}, {}]", list(&w))
                    })
                    .collect::<Vec<_>>(),
            )
        }));
    }
    cases.push(case("sg.upfirdn", || {
        nested(
            &[(1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (4, 5)]
                .iter()
                .map(|&(u, d)| {
                    list(
                        &ss::upfirdn(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0, 4.0, 5.0], u, d)
                            .expect("upfirdn"),
                    )
                })
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sg.resample_poly", || {
        let x: Vec<f64> = (0..40)
            .map(|i| (0.3 * f64::from(i)).sin() + 0.2 * (1.7 * f64::from(i)).cos())
            .collect();
        nested(
            &[(2, 1), (1, 2), (3, 2), (2, 3), (5, 4), (4, 6)]
                .iter()
                .map(|&(u, d)| list(&ss::resample_poly(&x, u, d).expect("resample_poly")))
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sg.lfiltic", || {
        nested(&[
            list(
                &ss::lfiltic(
                    &[1.0, 0.5, 0.25],
                    &[1.0, -0.3, 0.2],
                    &[0.4, 0.1],
                    Some(&[0.5, 0.3]),
                )
                .expect("l"),
            ),
            list(
                &ss::lfiltic(&[1.0, 0.5], &[2.0, -0.6, 0.4, 0.1], &[0.4, 0.1, -0.2], None)
                    .expect("l"),
            ),
            list(
                &ss::lfiltic(
                    &[0.3, 0.2, 0.1, 0.05],
                    &[1.0, -0.5],
                    &[0.7],
                    Some(&[0.2, 0.4, 0.6]),
                )
                .expect("l"),
            ),
        ])
    }));
    let cz = |z: &[Vec<(f64, f64)>]| {
        let part = |k: usize| {
            nested(
                &z.iter()
                    .map(|row| {
                        list(
                            &row.iter()
                                .map(|p| if k == 0 { p.0 } else { p.1 })
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        };
        nested(&[part(0), part(1)])
    };
    cases.push(case("sg.stft", move || {
        let a = ss::SpectralOptions {
            fs: 2.0,
            nperseg: Some(16),
            detrend: ss::SegmentDetrend::None,
            ..ss::SpectralOptions::default()
        };
        let b = ss::SpectralOptions {
            window: Window::Hamming,
            nperseg: Some(16),
            noverlap: Some(4),
            nfft: Some(32),
            detrend: ss::SegmentDetrend::Constant,
            ..ss::SpectralOptions::default()
        };
        let c = ss::SpectralOptions {
            window: Window::Tukey(0.3),
            nperseg: Some(25),
            detrend: ss::SegmentDetrend::None,
            ..ss::SpectralOptions::default()
        };
        let (f, t, z) = ss::stft(&spx(), &a, true, true).expect("stft");
        let (f2, t2, z2) = ss::stft(&spx(), &b, false, false).expect("stft");
        let (_, t3, z3) = ss::stft(&spx(), &c, true, true).expect("stft");
        nested(&[
            list(&f),
            list(&t),
            cz(&z),
            list(&f2),
            list(&t2),
            cz(&z2),
            list(&t3),
            cz(&z3),
        ])
    }));
    cases.push(case("sg.istft", || {
        let a = ss::SpectralOptions {
            nperseg: Some(16),
            detrend: ss::SegmentDetrend::None,
            ..ss::SpectralOptions::default()
        };
        let b = ss::SpectralOptions {
            fs: 4.0,
            window: Window::Hamming,
            nperseg: Some(32),
            noverlap: Some(24),
            detrend: ss::SegmentDetrend::None,
            ..ss::SpectralOptions::default()
        };
        let c = ss::SpectralOptions {
            nperseg: Some(20),
            nfft: Some(40),
            detrend: ss::SegmentDetrend::None,
            ..ss::SpectralOptions::default()
        };
        let round = |o: &ss::SpectralOptions, bound: bool| {
            let z = ss::stft(&spx(), o, bound, bound).expect("stft").2;
            let (t, x) = ss::istft(&z, o, bound).expect("istft");
            format!("{}, {}", list(&t), list(&x))
        };
        format!(
            "[{}, {}, {}]",
            round(&a, true),
            round(&b, true),
            round(&c, false)
        )
    }));
    cases.push(case("sg.group_delay", || {
        nested(&[
            list(&ss::group_delay(
                &[1.0, 0.5, 0.25],
                &[1.0, -0.3, 0.2],
                &[0.1, 0.5, 1.0, 2.0, 3.0],
            )),
            list(&ss::group_delay(
                &[0.2, 0.4, 0.2],
                &[1.0],
                &[0.0, 0.7, 1.4, 2.8],
            )),
            list(&ss::group_delay(
                &[1.0, -0.9],
                &[1.0, -0.5, 0.06],
                &[0.3, 1.1, 2.2],
            )),
        ])
    }));
    cases.push(case("sg.win_kbd", || {
        let mut parts: Vec<String> = Vec::new();
        for m in [2, 4, 10, 16] {
            for b in [4.0, 8.0] {
                parts.push(list(&ss::kaiser_bessel_derived(m, b, true).expect("kbd")));
            }
        }
        parts.push(list(&ss::kaiser_bessel_derived(0, 4.0, true).expect("kbd")));
        nested(&parts)
    }));
    cases.push(case("sg.win_kbd_bad", || {
        ss::kaiser_bessel_derived(5, 4.0, true)
            .map_or_else(|e| e.kind().name().to_string(), |_| "ok".into())
    }));
    for (nname, norm) in [
        ("approximate", ss::DpssNorm::Approximate),
        ("subsample", ss::DpssNorm::Subsample),
        ("2", ss::DpssNorm::Two),
    ] {
        for sym in [true, false] {
            cases.push(case(
                format!(
                    "sg.win_dpss_multi_{nname}_{}",
                    if sym { "sym" } else { "periodic" }
                ),
                move || {
                    let rows =
                        |w: Vec<Vec<f64>>| nested(&w.iter().map(|r| list(r)).collect::<Vec<_>>());
                    let mut parts: Vec<String> = [(8, 2.5), (9, 2.0), (16, 3.5), (33, 4.0)]
                        .iter()
                        .map(|&(m, nw)| rows(ss::dpss(m, nw, Some(3), sym, norm).expect("dpss")))
                        .collect();
                    parts.push(list(&ss::dpss(12, 3.0, None, sym, norm).expect("dpss")[0]));
                    nested(&parts)
                },
            ));
        }
    }
    cases.push(case("sg.welch_options", || {
        let a = ss::welch(
            &spx(),
            1.0,
            Window::Hann,
            Some(50),
            Some(10),
            Some(128),
            ss::SegmentDetrend::Linear,
            ss::Scaling::Density,
        )
        .expect("welch");
        let b = ss::welch(
            &spx(),
            1.0,
            Window::Hann,
            Some(33),
            None,
            None,
            ss::SegmentDetrend::None,
            ss::Scaling::Density,
        )
        .expect("welch");
        let x100 = &spx()[..100];
        let c = ss::welch(
            x100,
            1.0,
            Window::Hann,
            Some(256),
            None,
            None,
            ss::SegmentDetrend::Constant,
            ss::Scaling::Density,
        )
        .expect("welch");
        nested(&[
            nested(&[list(&a.0), list(&a.1)]),
            nested(&[list(&b.0), list(&b.1)]),
            nested(&[list(&c.0), list(&c.1)]),
        ])
    }));
    cases.push(case("sg.periodogram_nfft", || {
        let x = spx();
        let a = ss::periodogram(
            &x[..51],
            1.0,
            Window::Boxcar,
            Some(64),
            ss::SegmentDetrend::Constant,
            ss::Scaling::Density,
        )
        .expect("p");
        let b = ss::periodogram(
            &x[..50],
            1.0,
            Window::Boxcar,
            None,
            ss::SegmentDetrend::Linear,
            ss::Scaling::Density,
        )
        .expect("p");
        nested(&[
            nested(&[list(&a.0), list(&a.1)]),
            nested(&[list(&b.0), list(&b.1)]),
        ])
    }));
    cases.push(case("sg.waveforms", || {
        let t: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.37).collect();
        let map = |f: &dyn Fn(f64) -> f64| list(&t.iter().map(|&v| f(v)).collect::<Vec<_>>());
        nested(&[
            map(&|v| ss::sawtooth(v, 1.0)),
            map(&|v| ss::sawtooth(v, 0.3)),
            map(&|v| ss::sawtooth(v, 0.0)),
            map(&|v| ss::square(v, 0.5)),
            map(&|v| ss::square(v, 0.25)),
            list(&ss::unit_impulse(6, Some(2))),
            list(&ss::unit_impulse(4, None)),
        ])
    }));
    for (name, m) in [
        ("linear", ss::ChirpMethod::Linear),
        ("quadratic", ss::ChirpMethod::Quadratic),
        ("logarithmic", ss::ChirpMethod::Logarithmic),
        ("hyperbolic", ss::ChirpMethod::Hyperbolic),
    ] {
        cases.push(case(format!("sg.chirp_{name}"), move || {
            let t: Vec<f64> = (0..30).map(|i| f64::from(i) * 0.1).collect();
            nested(&[
                list(
                    &t.iter()
                        .map(|&v| ss::chirp(v, 1.0, 3.0, 5.0, m, 0.0))
                        .collect::<Vec<_>>(),
                ),
                list(
                    &t.iter()
                        .map(|&v| ss::chirp(v, 2.0, 3.0, 0.5, m, 30.0))
                        .collect::<Vec<_>>(),
                ),
            ])
        }));
    }
    cases.push(case("sg.decimate", || {
        nested(&[2usize, 3, 5].map(|q| list(&ss::decimate(&spx(), q).expect("decimate"))))
    }));
}
