//! `correlate1d` (several outputs per pass along the last axis, whole rows along the others) against the sum written out, to the bit.

use num_rs::ndarray::NdArray;
use sci_rs::ndimage::{BoundaryMode, correlate1d};

fn reference(
    data: &[f64],
    shape: &[usize],
    w: &[f64],
    ax: usize,
    mode: BoundaryMode,
    cval: f64,
    origin: isize,
) -> Vec<f64> {
    let strides: Vec<usize> = (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect();
    let n = shape[ax] as isize;
    let centre = (w.len() / 2) as isize + origin;
    (0..data.len())
        .map(|flat| {
            let pos = (flat / strides[ax]) % shape[ax];
            let line0 = flat - pos * strides[ax];
            let mut acc = 0.0;
            for (k, wk) in w.iter().enumerate() {
                let j = pos as isize - centre + k as isize;
                let v = if (0..n).contains(&j) {
                    data[line0 + j as usize * strides[ax]]
                } else {
                    match mode {
                        BoundaryMode::Nearest => {
                            data[line0 + j.clamp(0, n - 1) as usize * strides[ax]]
                        }
                        BoundaryMode::Wrap => data[line0 + j.rem_euclid(n) as usize * strides[ax]],
                        _ => cval,
                    }
                };
                acc += wk * v;
            }
            acc
        })
        .collect()
}

#[test]
fn correlate1d_equals_the_written_out_sum() {
    for shape in [vec![23usize], vec![5, 17], vec![4, 3, 9], vec![7, 2, 6, 3]] {
        let len: usize = shape.iter().product();
        let data: Vec<f64> = (0..len)
            .map(|i| ((i * 7919) % 101) as f64 / 13.0 - 3.0)
            .collect();
        let a = NdArray::from_vec(data.clone(), &shape).expect("shape");
        for size in [1usize, 2, 3, 4, 5, 8, 25, 40] {
            let w: Vec<f64> = (0..size).map(|k| 1.0 / (k as f64 + 1.5) - 0.2).collect();
            for origin in [-1isize, 0, 1] {
                if size == 1 && origin != 0 {
                    continue;
                }
                for mode in [
                    BoundaryMode::Constant,
                    BoundaryMode::Nearest,
                    BoundaryMode::Wrap,
                ] {
                    for ax in 0..shape.len() {
                        // the window must be allowed by the origin: |origin| <= size / 2
                        if origin.unsigned_abs() > size / 2 {
                            continue;
                        }
                        let got = correlate1d(&a, &w, ax as isize, mode, 0.5, origin)
                            .expect("filter")
                            .to_vec();
                        let want = reference(&data, &shape, &w, ax, mode, 0.5, origin);
                        for (k, (g, e)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                e.to_bits(),
                                "shape {shape:?} size {size} origin {origin} {mode:?} axis {ax} at {k}"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn reference_nd(
    data: &[f64],
    shape: &[usize],
    w: &[f64],
    wshape: &[usize],
    mode: BoundaryMode,
    cval: f64,
    origins: &[isize],
) -> Vec<f64> {
    let nd = shape.len();
    let strides =
        |s: &[usize]| -> Vec<usize> { (0..s.len()).map(|d| s[d + 1..].iter().product()).collect() };
    let (st, wst) = (strides(shape), strides(wshape));
    (0..data.len())
        .map(|flat| {
            let mut acc = 0.0;
            for (wk, wv) in w.iter().enumerate() {
                let mut at = 0;
                let mut inside = true;
                for d in 0..nd {
                    let pos = (flat / st[d]) % shape[d];
                    let k = (wk / wst[d]) % wshape[d];
                    let j = pos as isize + k as isize - (wshape[d] / 2) as isize - origins[d];
                    let n = shape[d] as isize;
                    let jj = if (0..n).contains(&j) {
                        Some(j as usize)
                    } else {
                        match mode {
                            BoundaryMode::Nearest => Some(j.clamp(0, n - 1) as usize),
                            BoundaryMode::Wrap => Some(j.rem_euclid(n) as usize),
                            _ => None,
                        }
                    };
                    match jj {
                        Some(jj) => at += jj * st[d],
                        None => inside = false,
                    }
                }
                acc += wv * if inside { data[at] } else { cval };
            }
            acc
        })
        .collect()
}

#[test]
fn n_dimensional_correlate_equals_the_written_out_sum() {
    use sci_rs::ndimage::correlate_origin;
    let cases: [(&[usize], &[usize]); 7] = [
        (&[9, 11], &[3, 3]),
        (&[9, 11], &[2, 4]),
        (&[6, 5], &[5, 1]),
        (&[4, 3], &[7, 7]),
        (&[5, 6, 7], &[3, 2, 4]),
        (&[3, 4, 5], &[1, 3, 1]),
        (&[13], &[4]),
    ];
    for (shape, wshape) in cases {
        let len: usize = shape.iter().product();
        let data: Vec<f64> = (0..len)
            .map(|i| ((i * 6007) % 97) as f64 / 11.0 - 4.0)
            .collect();
        let wlen: usize = wshape.iter().product();
        let w: Vec<f64> = (0..wlen)
            .map(|k| ((k * 31) % 17) as f64 / 9.0 - 0.8)
            .collect();
        let a = NdArray::from_vec(data.clone(), shape).expect("shape");
        let wa = NdArray::from_vec(w.clone(), wshape).expect("weights");
        for mode in [
            BoundaryMode::Constant,
            BoundaryMode::Nearest,
            BoundaryMode::Wrap,
        ] {
            for origins in [
                vec![0isize; shape.len()],
                wshape.iter().map(|&s| if s > 2 { 1 } else { 0 }).collect(),
            ] {
                let got = correlate_origin(&a, &wa, mode, 0.25, &origins)
                    .expect("correlate")
                    .to_vec();
                let want = reference_nd(&data, shape, &w, wshape, mode, 0.25, &origins);
                for (k, (g, e)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "shape {shape:?} kernel {wshape:?} {mode:?} {origins:?} at {k}"
                    );
                }
            }
        }
    }
}

#[test]
fn rank_filters_equal_the_sorted_window() {
    use sci_rs::ndimage::rank_filter;
    let cases: [(&[usize], &[usize]); 6] = [
        (&[9, 11], &[3, 3]),
        (&[9, 11], &[2, 4]),
        (&[6, 5], &[1, 5]),
        (&[3, 4], &[5, 7]),
        (&[5, 6, 7], &[3, 2, 4]),
        (&[17], &[4]),
    ];
    for (shape, wshape) in cases {
        let len: usize = shape.iter().product();
        let data: Vec<f64> = (0..len)
            .map(|i| ((i * 6007) % 97) as f64 / 11.0 - 4.0)
            .collect();
        let a = NdArray::from_vec(data.clone(), shape).expect("shape");
        let count: usize = wshape.iter().product();
        for mode in [
            BoundaryMode::Constant,
            BoundaryMode::Nearest,
            BoundaryMode::Wrap,
        ] {
            for rank in [
                0isize,
                1,
                (count / 2) as isize,
                count as isize - 2,
                count as isize - 1,
            ] {
                if rank < 0 {
                    continue;
                }
                let got = rank_filter(&a, rank, wshape, mode, 0.3)
                    .expect("rank")
                    .to_vec();
                // the window of each position: a correlation with the identity at one kernel element gives its values in turn
                let mut windows = vec![Vec::new(); len];
                for wk in 0..count {
                    let mut unit = vec![0.0; count];
                    unit[wk] = 1.0;
                    let col = reference_nd(
                        &data,
                        shape,
                        &unit,
                        wshape,
                        mode,
                        0.3,
                        &vec![0; shape.len()],
                    );
                    for (w, v) in windows.iter_mut().zip(col) {
                        w.push(v);
                    }
                }
                for (k, w) in windows.iter_mut().enumerate() {
                    w.sort_by(f64::total_cmp);
                    assert_eq!(
                        got[k].to_bits(),
                        w[rank as usize].to_bits(),
                        "shape {shape:?} window {wshape:?} {mode:?} rank {rank} at {k}"
                    );
                }
            }
        }
    }
}
