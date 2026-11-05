//! `sci_rs::ndimage` against `scipy.ndimage`.

use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;
use sci_rs::ndimage::{self as nd, BoundaryMode};

use super::golden::{Case, check_by, rep};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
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

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    filters(&mut cases);
    morphology(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("nd."), &all_cases());
}
