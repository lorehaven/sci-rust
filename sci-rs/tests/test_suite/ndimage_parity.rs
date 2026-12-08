//! `sci_rs::ndimage` against `scipy.ndimage`.

use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;
use sci_rs::ndimage::{self as nd, BoundaryMode};

use super::golden::{Case, check_by, rep};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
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

fn nested(parts: &[String]) -> String {
    format!("[{}]", parts.join(", "))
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

fn ok(r: sci_rs::Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

fn image() -> NdArray<f64> {
    let v: Vec<f64> = (0..6)
        .flat_map(|i| {
            (0..7).map(move |j| {
                f64::from((i * 7 + j * 3) % 11) * 0.5 + if (i + j) % 3 == 0 { 0.3 } else { 0.0 }
            })
        })
        .collect();
    NdArray::from_vec(v, &[6, 7]).expect("image")
}

fn binary() -> NdArray<f64> {
    let rows: [[u8; 8]; 7] = [
        [0, 1, 1, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 1, 0, 1, 1],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 1, 1, 1, 1],
    ];
    NdArray::from_vec(
        rows.iter().flatten().map(|&v| f64::from(v)).collect(),
        &[7, 8],
    )
    .expect("binary")
}

fn vec1() -> NdArray<f64> {
    NdArray::from_values(vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
}

fn w2(rows: &[&[f64]]) -> NdArray<f64> {
    NdArray::from_vec(
        rows.iter().flat_map(|r| r.iter().copied()).collect(),
        &[rows.len(), rows[0].len()],
    )
    .expect("weights")
}

fn int_matrix(a: &NdArray<f64>) -> String {
    rep(a).replace(".0,", ",").replace(".0]", "]")
}

fn filters(cases: &mut Vec<Case>) {
    let modes = [
        ("reflect", BoundaryMode::Reflect),
        ("constant", BoundaryMode::Constant),
        ("nearest", BoundaryMode::Nearest),
        ("mirror", BoundaryMode::Mirror),
        ("wrap", BoundaryMode::Wrap),
    ];
    for (name, m) in modes {
        cases.push(case(format!("nd.correlate1d_{name}"), move || {
            let cfg: [(&[f64], isize); 5] = [
                (&[1.0, 2.0, 3.0], 0),
                (&[1.0, 2.0, 3.0, 4.0], 0),
                (&[0.5, -1.0, 2.0], 1),
                (&[1.0, 0.0, -1.0, 2.0, 3.0], -1),
                (&[2.0], 0),
            ];
            nested(&cfg.map(|(w, o)| ok(nd::correlate1d(&vec1(), w, 0, m, 2.0, o))))
        }));
        cases.push(case(format!("nd.convolve1d_{name}"), move || {
            let cfg: [(&[f64], isize); 4] = [
                (&[1.0, 2.0, 3.0], 0),
                (&[1.0, 2.0, 3.0, 4.0], 0),
                (&[0.5, -1.0, 2.0], 1),
                (&[1.0, 0.0, -1.0, 2.0, 3.0], 0),
            ];
            nested(&cfg.map(|(w, o)| ok(nd::convolve1d(&vec1(), w, 0, m, 2.0, o))))
        }));
        cases.push(case(format!("nd.correlate_{name}"), move || {
            let ws = [
                w2(&[&[1.0, 2.0, 1.0], &[0.0, 0.0, 0.0], &[-1.0, -2.0, -1.0]]),
                w2(&[&[1.0, 0.0], &[0.0, -1.0]]),
                w2(&[&[1.0, 2.0, 3.0, 4.0, 5.0]]),
                w2(&[&[1.0], &[2.0], &[3.0]]),
            ];
            nested(&ws.map(|w| ok(nd::correlate(&image(), &w, m, 1.0))))
        }));
        cases.push(case(format!("nd.convolve_{name}"), move || {
            let ws = [
                w2(&[&[1.0, 2.0, 1.0], &[0.0, 0.0, 0.0], &[-1.0, -2.0, -1.0]]),
                w2(&[&[1.0, 0.0], &[0.0, -1.0]]),
                w2(&[&[1.0, 2.0, 3.0, 4.0, 5.0]]),
            ];
            nested(&ws.map(|w| ok(nd::convolve(&image(), &w, m, 1.0))))
        }));
        cases.push(case(format!("nd.gaussian_{name}"), move || {
            let a = image();
            let mut parts: Vec<String> = (0..4)
                .map(|o| ok(nd::gaussian_filter1d(&a, 1.3, 1, o, m, 1.0, 4.0)))
                .collect();
            parts.push(ok(nd::gaussian_filter(&a, 0.8, 0, m, 1.0, 4.0)));
            parts.push(ok(nd::gaussian_filter(&a, 1.5, 1, m, 0.0, 2.0)));
            nested(&parts)
        }));
        cases.push(case(format!("nd.uniform_{name}"), move || {
            let a = image();
            let mut parts: Vec<String> = (1..=5)
                .map(|s| ok(nd::uniform_filter(&a, s, m, 1.0)))
                .collect();
            parts.push(ok(nd::uniform_filter1d(&a, 3, 0, m, 1.0, -1)));
            nested(&parts)
        }));
        cases.push(case(format!("nd.derivative_{name}"), move || {
            let a = image();
            nested(&[
                ok(nd::sobel(&a, 0, m, 1.0)),
                ok(nd::sobel(&a, 1, m, 1.0)),
                ok(nd::prewitt(&a, 1, m, 1.0)),
                ok(nd::laplace(&a, m, 1.0)),
            ])
        }));
        cases.push(case(format!("nd.rank_{name}"), move || {
            let a = image();
            nested(&[
                ok(nd::minimum_filter(&a, &[3, 3], m, 1.0)),
                ok(nd::maximum_filter(&a, &[2, 4], m, 1.0)),
                ok(nd::median_filter(&a, &[3, 3], m, 1.0)),
                ok(nd::percentile_filter(&a, 30.0, &[3, 2], m, 1.0)),
                ok(nd::rank_filter(&a, -2, &[3, 3], m, 1.0)),
            ])
        }));
    }
}

fn morphology(cases: &mut Vec<Case>) {
    cases.push(case("nd.watershed", || {
        let make = |sh: &[usize], k: usize, hi: usize| -> (NdArray<f64>, NdArray<f64>) {
            let n: usize = sh.iter().product();
            let img: Vec<f64> = (0..n)
                .map(|i| (((i * i * 31 + i * 17 + k * 13 + (i >> 2) * 7) % 97) % hi) as f64)
                .collect();
            let mut mk = vec![0.0; n];
            for l in 1..=(2 + (k % 3)) {
                mk[(l * 37 + k * 11 + 5) % n] = if k >= 3 && l % 2 == 0 {
                    -(l as f64)
                } else {
                    l as f64
                };
            }
            (
                NdArray::from_vec(img, sh).expect("img"),
                NdArray::from_vec(mk, sh).expect("mk"),
            )
        };
        let mut rows: Vec<String> = Vec::new();
        for sh in [
            vec![9],
            vec![6, 5],
            vec![4, 7],
            vec![3, 4, 5],
            vec![2, 3, 3, 2],
        ] {
            for k in 0..6 {
                let (i, m) = make(&sh, k, 5);
                rows.push(list(&nd::watershed_ift(&i, &m, None).expect("ws").to_vec()));
            }
        }
        let (i, m) = make(&[5, 6], 1, 5);
        let st = NdArray::from_vec(vec![1.0; 9], &[3, 3]).expect("st");
        rows.push(list(
            &nd::watershed_ift(&i, &m, Some(&st)).expect("ws").to_vec(),
        ));
        let (i, m) = make(&[5, 5], 2, 300);
        rows.push(list(&nd::watershed_ift(&i, &m, None).expect("ws").to_vec()));
        let name = |r: sci_rs::Result<NdArray<f64>>| {
            r.map_or_else(|e| format!("'{}'", e.kind().name()), |_| "'ok'".to_string())
        };
        let frac = NdArray::from_vec(vec![0.5; 25], &[5, 5]).expect("f");
        rows.push(name(nd::watershed_ift(&frac, &m, None)));
        let z33 = NdArray::from_vec(vec![0.0; 9], &[3, 3]).expect("z");
        let z34 = NdArray::from_vec(vec![0.0; 12], &[3, 4]).expect("z");
        rows.push(name(nd::watershed_ift(&z33, &z34, None)));
        nested(&rows)
    }));
    cases.push(case("nd.label", || {
        let a = binary();
        let (l1, n1) = nd::label(&a, 1).expect("label");
        let (l2, n2) = nd::label(&a, 2).expect("label");
        let v = NdArray::from_values(vec![0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        nested(&[
            int_matrix(&l1),
            n1.to_string(),
            int_matrix(&l2),
            n2.to_string(),
            int_matrix(&nd::label(&v, 1).expect("label").0),
        ])
    }));
    cases.push(case("nd.morphology", || {
        let a = binary();
        let m = |r: sci_rs::Result<NdArray<f64>>| int_matrix(&r.expect("morphology"));
        nested(&[
            m(nd::binary_erosion(&a, 1)),
            m(nd::binary_dilation(&a, 1)),
            m(nd::binary_opening(&a, 1)),
            m(nd::binary_closing(&a, 1)),
            m(nd::binary_erosion(&a, 2)),
            m(nd::binary_dilation(&a, 2)),
        ])
    }));
    cases.push(case("nd.fill_holes", || {
        let rows: [[u8; 6]; 7] = [
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 1, 0, 1, 0, 0],
        ];
        let a = NdArray::from_vec(
            rows.iter().flatten().map(|&v| f64::from(v)).collect(),
            &[7, 6],
        )
        .expect("holes");
        int_matrix(&nd::binary_fill_holes(&a).expect("fill"))
    }));
    cases.push(case("nd.edt", || {
        let v = NdArray::from_values(vec![1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
        nested(&[
            ok(nd::distance_transform_edt(&binary())),
            ok(nd::distance_transform_edt(&v)),
        ])
    }));
    cases.push(case("nd.n_sum_labels", || {
        let (l, n) = nd::label(&binary(), 1).expect("label");
        let a = NdArray::from_vec(
            (0..7)
                .flat_map(|i| (0..8).map(move |j| f64::from((i * 3 + j * 5) % 7) + 1.0))
                .collect(),
            &[7, 8],
        )
        .expect("values");
        let all: Vec<usize> = (1..=n).collect();
        nested(&[
            list(&nd::sum_labels(&a, &l, &all).expect("sum")),
            list(&nd::sum_labels(&a, &l, &[2, 1, 3]).expect("sum")),
            nd::sum_labels(&a, &l, &[1]).expect("sum")[0].py_repr(),
            list(&nd::sum_labels(&a, &l, &[99]).expect("sum")),
        ])
    }));
    cases.push(case("nd.measurements", || {
        let (l, n) = nd::label(&binary(), 1).expect("label");
        let a2 = NdArray::from_vec(
            (0..7)
                .flat_map(|i| (0..8).map(move |j| f64::from((i * 3 + j * 5) % 7) + 1.0))
                .collect(),
            &[7, 8],
        )
        .expect("values");
        let idx: Vec<usize> = (1..=n).collect();
        let com = nd::center_of_mass(&a2, &l, &idx).expect("com");
        let objs = nd::find_objects(&l, n);
        nested(&[
            list(&nd::sum_labels(&a2, &l, &idx).expect("sum")),
            list(&nd::mean_labels(&a2, &l, &idx).expect("mean")),
            list(&nd::variance_labels(&a2, &l, &idx).expect("var")),
            list(&nd::minimum_labels(&a2, &l, &idx).expect("min")),
            list(&nd::maximum_labels(&a2, &l, &idx).expect("max")),
            nested(&com.iter().map(|c| list(c)).collect::<Vec<_>>()),
            nested(
                &objs
                    .iter()
                    .map(|o| {
                        nested(
                            &o.as_ref()
                                .map(|b| {
                                    b.iter()
                                        .map(|(s, e)| format!("({s}, {e})"))
                                        .collect::<Vec<_>>()
                                })
                                .unwrap_or_default(),
                        )
                    })
                    .collect::<Vec<_>>(),
            ),
        ])
    }));
}

fn interpolation(cases: &mut Vec<Case>) {
    use nd::InterpOptions;
    let modes = [
        ("constant", BoundaryMode::Constant),
        ("nearest", BoundaryMode::Nearest),
        ("reflect", BoundaryMode::Reflect),
        ("mirror", BoundaryMode::Mirror),
        ("wrap", BoundaryMode::Wrap),
        ("grid-wrap", BoundaryMode::GridWrap),
        ("grid-constant", BoundaryMode::GridConstant),
    ];
    for (name, mode) in modes {
        for order in 0..=5_usize {
            cases.push(case(format!("nd.interp_{name}_{order}"), move || {
                let o = InterpOptions {
                    order,
                    mode,
                    cval: 1.5,
                    prefilter: true,
                };
                let co = NdArray::from_vec(
                    vec![
                        -1.5, -0.3, 0.0, 0.7, 2.4, 3.0, 5.0, 5.5, 7.2, 0.5, 6.2, -2.0, 3.3, 8.1,
                        3.0, 6.0, -0.5, 2.2,
                    ],
                    &[2, 9],
                )
                .expect("coords");
                let a = image();
                let rot = |angle, reshape| ok(nd::rotate(&a, angle, reshape, &o));
                nested(&[
                    ok(nd::map_coordinates(&a, &co, &o)),
                    ok(nd::shift(&a, &[1.3, -2.2], &o)),
                    ok(nd::zoom(&a, &[1.7, 1.7], &o, false)),
                    ok(nd::zoom(&a, &[0.6, 0.45], &o, false)),
                    rot(30.0, true),
                    rot(-75.0, false),
                    ok(nd::affine_transform(
                        &a,
                        &[vec![0.9, 0.2], vec![-0.3, 1.1]],
                        &[0.5, -1.0],
                        Some(&[5, 8]),
                        &o,
                    )),
                ])
            }));
        }
        for order in 2..=5_usize {
            cases.push(case(format!("nd.spline_{name}_{order}"), move || {
                nested(&[
                    ok(nd::spline_filter(&image(), order, mode)),
                    ok(nd::spline_filter1d(&image(), order, 0, mode)),
                ])
            }));
        }
    }
    cases.push(case("nd.zoom_grid", || {
        let a = image();
        let o3 = InterpOptions {
            order: 3,
            mode: BoundaryMode::Constant,
            cval: 0.5,
            prefilter: true,
        };
        let o1 = InterpOptions {
            order: 1,
            mode: BoundaryMode::Nearest,
            cval: 0.0,
            prefilter: true,
        };
        nested(&[
            ok(nd::zoom(&a, &[1.7, 1.7], &o3, true)),
            ok(nd::zoom(&a, &[0.5, 2.0], &o1, true)),
        ])
    }));
}

fn extras(cases: &mut Vec<Case>) {
    let modes = [
        ("reflect", BoundaryMode::Reflect),
        ("constant", BoundaryMode::Constant),
        ("nearest", BoundaryMode::Nearest),
        ("mirror", BoundaryMode::Mirror),
        ("wrap", BoundaryMode::Wrap),
    ];
    for (name, m) in modes {
        cases.push(case(format!("nd.grey_{name}"), move || {
            let a = image();
            let c = 1.0;
            nested(&[
                ok(nd::grey_erosion(&a, &[3, 3], m, c)),
                ok(nd::grey_dilation(&a, &[3, 5], m, c)),
                ok(nd::grey_opening(&a, &[3, 3], m, c)),
                ok(nd::grey_closing(&a, &[3, 3], m, c)),
                ok(nd::morphological_gradient(&a, &[3, 3], m, c)),
                ok(nd::morphological_laplace(&a, &[3, 3], m, c)),
                ok(nd::white_tophat(&a, &[3, 3], m, c)),
                ok(nd::black_tophat(&a, &[5, 3], m, c)),
            ])
        }));
        cases.push(case(format!("nd.gaussderiv_{name}"), move || {
            nested(&[
                ok(nd::gaussian_laplace(&image(), 1.2, m, 1.0, 4.0)),
                ok(nd::gaussian_gradient_magnitude(&image(), 0.9, m, 1.0, 4.0)),
            ])
        }));
    }
    cases.push(case("nd.measure2", || {
        let (l, n) = nd::label(&binary(), 1).expect("label");
        let a2 = NdArray::from_vec(
            (0..7)
                .flat_map(|i| (0..8).map(move |j| f64::from((i * 3 + j * 5) % 7) + 1.0))
                .collect(),
            &[7, 8],
        )
        .expect("values");
        let idx: Vec<usize> = (1..=n).collect();
        let ex = nd::extrema(&a2, &l, &idx).expect("extrema");
        let ex_text: Vec<String> = ex
            .iter()
            .map(|(lo, hi, p, q)| nested(&[lo.py_repr(), hi.py_repr(), ints(p), ints(q)]))
            .collect();
        let hist: Vec<String> = nd::histogram_labels(&a2, 1.0, 7.0, 4, &l, &idx)
            .expect("hist")
            .iter()
            .map(|h| ints(h))
            .collect();
        nested(&[
            list(&nd::standard_deviation(&a2, &l, &idx).expect("std")),
            list(&nd::median_labels(&a2, &l, &idx).expect("median")),
            nested(&ex_text),
            nested(&hist),
        ])
    }));
}

fn fl(a: sci_rs::Result<NdArray<f64>>) -> String {
    ok(a)
}

fn more(cases: &mut Vec<Case>) {
    use nd::{DistanceMetric, InterpOptions};
    let modes = [
        ("reflect", BoundaryMode::Reflect),
        ("constant", BoundaryMode::Constant),
        ("nearest", BoundaryMode::Nearest),
        ("mirror", BoundaryMode::Mirror),
        ("wrap", BoundaryMode::Wrap),
    ];
    cases.push(case("nd.structure", || {
        let mut out: Vec<String> = [
            (1, 1),
            (2, 1),
            (2, 2),
            (3, 1),
            (3, 2),
            (3, 3),
            (0, 1),
            (2, 0),
        ]
        .iter()
        .map(|&(r, c)| fl(nd::generate_binary_structure(r, c)))
        .collect();
        let cross =
            NdArray::from_vec(vec![0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0], &[3, 3]).unwrap();
        let ones = NdArray::from_vec(vec![1.0; 9], &[3, 3]).unwrap();
        let c3 = nd::generate_binary_structure(3, 1).unwrap();
        let row = NdArray::from_vec(vec![0.0, 1.0, 1.0], &[1, 3]).unwrap();
        for (s, k) in [
            (&cross, 1),
            (&cross, 2),
            (&cross, 3),
            (&ones, 2),
            (&c3, 2),
            (&row, 3),
        ] {
            out.push(fl(nd::iterate_structure(s, k)));
        }
        nested(&out)
    }));
    cases.push(case("nd.hitmiss", || {
        let b = binary();
        let m = |v: &[f64], r: usize, c: usize| NdArray::from_vec(v.to_vec(), &[r, c]).unwrap();
        let s1 = m(&[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 3, 3);
        let s2 = m(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0], 3, 3);
        let ones = m(&[1.0; 9], 3, 3);
        let pair = m(&[1.0, 1.0], 1, 2);
        let triple = m(&[1.0, 1.0, 1.0], 1, 3);
        let zeros = m(&[0.0, 0.0, 0.0], 1, 3);
        let inv =
            NdArray::from_vec(b.to_vec().iter().map(|v| 1.0 - v).collect(), b.shape()).unwrap();
        nested(&[
            fl(nd::binary_hit_or_miss(&b, None, None)),
            fl(nd::binary_hit_or_miss(&b, Some(&s1), Some(&s2))),
            fl(nd::binary_hit_or_miss(&b, Some(&ones), None)),
            fl(nd::binary_hit_or_miss(&b, Some(&pair), None)),
            fl(nd::binary_hit_or_miss(&inv, Some(&triple), Some(&zeros))),
        ])
    }));
    cases.push(case("nd.propagation", || {
        let b = binary();
        let seed = |r: usize, c: usize| {
            let mut v = vec![0.0; 56];
            v[r * 8 + c] = 1.0;
            NdArray::from_vec(v, &[7, 8]).unwrap()
        };
        let (s1, s2) = (seed(0, 1), seed(4, 3));
        let full = NdArray::from_vec(vec![1.0; 9], &[3, 3]).unwrap();
        let vert =
            NdArray::from_vec(vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], &[3, 3]).unwrap();
        nested(&[
            fl(nd::binary_propagation(&s1, None, Some(&b))),
            fl(nd::binary_propagation(&s2, None, Some(&b))),
            fl(nd::binary_propagation(&s2, Some(&full), Some(&b))),
            fl(nd::binary_propagation(&s1, None, None)),
            fl(nd::binary_propagation(&s1, Some(&vert), Some(&b))),
        ])
    }));
    cases.push(case("nd.generic_filter", move || {
        let a = image();
        let mut out = Vec::new();
        for size in [[3, 3], [2, 4], [1, 5]] {
            for (_, m) in modes {
                out.push(fl(nd::generic_filter(
                    &a,
                    |v| {
                        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                            - v.iter().copied().fold(f64::INFINITY, f64::min)
                    },
                    &size,
                    None,
                    m,
                    1.0,
                )));
            }
        }
        let fp = [true, false, true, false, true, false, true, true, false];
        out.push(fl(nd::generic_filter(
            &a,
            |v| v.iter().enumerate().map(|(i, x)| x * (i + 1) as f64).sum(),
            &[3, 3],
            Some(&fp),
            BoundaryMode::Nearest,
            0.0,
        )));
        nested(&out)
    }));
    cases.push(case("nd.generic_filter1d", move || {
        let a = image();
        let mut out = Vec::new();
        for ax in [0, 1] {
            for (name, m) in modes {
                if !["reflect", "constant", "wrap"].contains(&name) {
                    continue;
                }
                for o in [0, 1, -1] {
                    out.push(fl(nd::generic_filter1d(
                        &a,
                        |i, o| {
                            for (j, v) in o.iter_mut().enumerate() {
                                *v = i[j] + 2.0 * i[j + 1] + i[j + 2];
                            }
                        },
                        3,
                        ax,
                        m,
                        0.5,
                        o,
                    )));
                }
            }
        }
        nested(&out)
    }));
    cases.push(case("nd.minmax1d", move || {
        let a = image();
        let mut out = Vec::new();
        for is_min in [true, false] {
            for size in 1..=4usize {
                for ax in [0, 1] {
                    for (name, m) in modes {
                        if !["reflect", "constant", "nearest"].contains(&name) {
                            continue;
                        }
                        for o in [0isize, 1] {
                            if o > ((size - 1) / 2) as isize {
                                continue;
                            }
                            out.push(fl(if is_min {
                                nd::minimum_filter1d(&a, size, ax, m, 1.0, o)
                            } else {
                                nd::maximum_filter1d(&a, size, ax, m, 1.0, o)
                            }));
                        }
                    }
                }
            }
        }
        nested(&out)
    }));
    cases.push(case("nd.generic_deriv", move || {
        let a = image();
        let mut out = Vec::new();
        for m in [
            BoundaryMode::Reflect,
            BoundaryMode::Constant,
            BoundaryMode::Wrap,
        ] {
            out.push(fl(nd::generic_gradient_magnitude(&a, nd::sobel, m, 1.0)));
        }
        for m in [
            BoundaryMode::Reflect,
            BoundaryMode::Constant,
            BoundaryMode::Nearest,
        ] {
            out.push(fl(nd::generic_laplace(
                &a,
                |x, ax, mo, cv| nd::correlate1d(x, &[1.0, -2.0, 1.0], ax, mo, cv, 0),
                m,
                1.0,
            )));
        }
        out.push(fl(nd::generic_gradient_magnitude(
            &a,
            nd::prewitt,
            BoundaryMode::Reflect,
            0.0,
        )));
        nested(&out)
    }));
    cases.push(case("nd.geometric", || {
        let a = image();
        let mut out = Vec::new();
        for order in [0usize, 1, 3] {
            for mode in [
                BoundaryMode::Constant,
                BoundaryMode::Nearest,
                BoundaryMode::Mirror,
            ] {
                let o = InterpOptions {
                    order,
                    mode,
                    cval: -1.0,
                    prefilter: true,
                };
                out.push(fl(nd::geometric_transform(
                    &a,
                    |c| vec![c[0] as f64 * 0.8 + 0.5, c[1] as f64 * 1.1 - 0.3],
                    &o,
                )));
            }
        }
        let o = InterpOptions {
            order: 1,
            mode: BoundaryMode::Constant,
            cval: 0.0,
            prefilter: true,
        };
        out.push(fl(nd::geometric_transform(
            &a,
            |c| vec![c[1] as f64 * 0.7, c[0] as f64 * 0.9],
            &o,
        )));
        nested(&out)
    }));
    cases.push(case("nd.labeled", || {
        let (l, n) = nd::label(&binary(), 1).unwrap();
        let a = NdArray::from_vec(
            (0..7)
                .flat_map(|i| (0..8).map(move |j| f64::from((i * 3 + j * 5) % 7) + 1.0))
                .collect(),
            &[7, 8],
        )
        .unwrap();
        let idx: Vec<usize> = (1..=n + 1).collect();
        let fold = |v: &[f64], init: f64, f: fn(f64, f64) -> f64| v.iter().copied().fold(init, f);
        let med = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(f64::total_cmp);
            let k = s.len();
            if k % 2 == 1 {
                s[k / 2]
            } else {
                0.5 * (s[k / 2 - 1] + s[k / 2])
            }
        };
        let lc = |f: &dyn Fn(&[f64]) -> f64| {
            list(&nd::labeled_comprehension(&a, &l, &idx, f, -1.0).unwrap())
        };
        let real: Vec<usize> = (1..=n).collect();
        let pos = |v: Vec<Vec<usize>>| nested(&v.iter().map(|p| ints(p)).collect::<Vec<_>>());
        nested(&[
            lc(&|v| v.iter().sum()),
            lc(&|v| fold(v, f64::NEG_INFINITY, f64::max)),
            lc(&med),
            lc(&|v| fold(v, f64::NEG_INFINITY, f64::max) - fold(v, f64::INFINITY, f64::min)),
            lc(&|v| v.len() as f64),
            pos(nd::maximum_position(&a, &l, &real).unwrap()),
            pos(nd::minimum_position(&a, &l, &real).unwrap()),
        ])
    }));
    cases.push(case("nd.value_indices", || {
        let a = NdArray::from_vec(
            (0..7)
                .flat_map(|i| (0..8).map(move |j| f64::from((i * 3 + j * 5) % 7) + 1.0))
                .collect(),
            &[7, 8],
        )
        .unwrap();
        let show = |v: nd::ValueIndices| {
            nested(
                &v.iter()
                    .map(|(k, ax)| {
                        nested(&[
                            k.py_repr(),
                            nested(&ax.iter().map(|x| ints(x)).collect::<Vec<_>>()),
                        ])
                    })
                    .collect::<Vec<_>>(),
            )
        };
        nested(&[
            show(nd::value_indices(&a, None)),
            show(nd::value_indices(&a, Some(3.0))),
        ])
    }));
    cases.push(case("nd.cdt_vectorized", || {
        let a = NdArray::from_vec(
            vec![
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0,
            ],
            &[4, 4],
        )
        .unwrap();
        let ones = NdArray::from_vec(vec![1.0; 9], &[3, 3]).unwrap();
        let b =
            NdArray::from_vec((0..20).map(|i| f64::from(i).powf(1.3)).collect(), &[4, 5]).unwrap();
        let median = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(f64::total_cmp);
            let n = s.len();
            if n % 2 == 1 {
                s[n / 2]
            } else {
                0.5 * (s[n / 2 - 1] + s[n / 2])
            }
        };
        nested(&[
            fl(nd::distance_transform_cdt(&a, DistanceMetric::Chessboard)),
            fl(nd::distance_transform_cdt(&a, DistanceMetric::CityBlock)),
            fl(nd::distance_transform_cdt(
                &ones,
                DistanceMetric::Chessboard,
            )),
            fl(nd::vectorized_filter(
                &b,
                median,
                &[3, 3],
                BoundaryMode::Reflect,
                0.0,
            )),
            fl(nd::vectorized_filter(
                &b,
                |v| v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                &[2, 3],
                BoundaryMode::Constant,
                1.0,
            )),
        ])
    }));
    cases.push(case("nd.dist_bf", || {
        let b = binary();
        let two = NdArray::from_vec(
            vec![
                1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ],
            &[2, 7],
        )
        .unwrap();
        nested(&[
            fl(nd::distance_transform_bf(&b, DistanceMetric::Euclidean)),
            fl(nd::distance_transform_bf(&b, DistanceMetric::CityBlock)),
            fl(nd::distance_transform_bf(&b, DistanceMetric::Chessboard)),
            fl(nd::distance_transform_bf(&two, DistanceMetric::Euclidean)),
        ])
    }));
}

fn spectrum(
    shape: &[usize],
    scale: (f64, f64),
    shift: f64,
    imag: f64,
) -> NdArray<num_core::Complex<f64>> {
    let total: usize = shape.iter().product();
    let v: Vec<num_core::Complex<f64>> = (0..total)
        .map(|i| {
            let x = i as f64 - shift;
            num_core::Complex {
                re: x * scale.0,
                im: x * scale.1 + imag,
            }
        })
        .collect();
    NdArray::from_vec(v, shape).expect("spectrum")
}

fn parts(a: &NdArray<num_core::Complex<f64>>) -> String {
    let re = NdArray::from_vec(a.to_vec().iter().map(|z| z.re).collect(), a.shape()).expect("re");
    let im = NdArray::from_vec(a.to_vec().iter().map(|z| z.im).collect(), a.shape()).expect("im");
    nested(&[rep(&re), rep(&im)])
}

fn fourier(cases: &mut Vec<Case>) {
    cases.push(case("nd.fourier", || {
        // the same three test spectra as the generator: (x - shift) * (re, im) + i * imag
        let z1 = spectrum(&[8], (1.0, 0.3), 2.5, 0.5);
        let z2 = spectrum(&[4, 6], (0.4, -0.2), 7.0, 1.5);
        let total = 60usize;
        let z3 = NdArray::from_vec(
            (0..total)
                .map(|i| num_core::Complex {
                    re: (i as f64 - 20.0) * 0.1,
                    im: 0.2 * i as f64,
                })
                .collect(),
            &[3, 4, 5],
        )
        .expect("z3");
        let mut out = Vec::new();
        for (x, a) in [
            (&z1, vec![1.3]),
            (&z2, vec![1.0, 2.0]),
            (&z3, vec![0.7, 1.1, 1.6]),
        ] {
            out.push(parts(&nd::fourier_gaussian(x, &a, -1, -1).unwrap()));
            out.push(parts(&nd::fourier_uniform(x, &a, -1, -1).unwrap()));
            out.push(parts(&nd::fourier_shift(x, &a, -1, -1).unwrap()));
            out.push(parts(&nd::fourier_ellipsoid(x, &a, -1, -1).unwrap()));
        }
        out.push(parts(&nd::fourier_gaussian(&z2, &[1.2], 10, 1).unwrap()));
        out.push(parts(&nd::fourier_shift(&z2, &[0.5, 2.5], 9, 0).unwrap()));
        out.push(parts(
            &nd::fourier_uniform(&z2, &[2.0, 1.5], -1, 0).unwrap(),
        ));
        out.push(parts(&nd::fourier_ellipsoid(&z3, &[1.5], 7, -1).unwrap()));
        out.push(parts(&nd::fourier_ellipsoid(&z2, &[2.0], -1, -1).unwrap()));
        nested(&out)
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    filters(&mut cases);
    morphology(&mut cases);
    fourier(&mut cases);
    interpolation(&mut cases);
    extras(&mut cases);
    more(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("nd."), &all_cases());
}
