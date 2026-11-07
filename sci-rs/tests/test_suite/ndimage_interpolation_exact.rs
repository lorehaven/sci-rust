//! `shift` and `zoom` (the stencil of each axis worked out once per index) against `map_coordinates` at the same coordinates (worked out
//! for each point), to the bit, for every order and mode.

use num_rs::ndarray::NdArray;
use sci_rs::ndimage::{BoundaryMode, InterpOptions, map_coordinates, shift, zoom};

fn image(h: usize, w: usize) -> NdArray<f64> {
    let data: Vec<f64> = (0..h * w)
        .map(|i| ((i * 7919) % 103) as f64 / 17.0 - 2.5)
        .collect();
    NdArray::from_vec(data, &[h, w]).expect("shape")
}

fn coordinates(rows: &[f64], cols: &[f64]) -> NdArray<f64> {
    let (h, w) = (rows.len(), cols.len());
    let mut v = Vec::with_capacity(2 * h * w);
    for r in rows {
        for _ in 0..w {
            v.push(*r);
        }
    }
    for _ in 0..h {
        v.extend_from_slice(cols);
    }
    NdArray::from_vec(v, &[2, h, w]).expect("coordinates")
}

fn same(a: &NdArray<f64>, b: &NdArray<f64>, what: &str) {
    assert_eq!(a.shape(), b.shape(), "{what}");
    for (k, (x, y)) in a.to_vec().iter().zip(b.to_vec()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what} at {k}");
    }
}

#[test]
fn shift_and_zoom_equal_map_coordinates() {
    let modes = [
        BoundaryMode::Constant,
        BoundaryMode::Nearest,
        BoundaryMode::Mirror,
        BoundaryMode::Reflect,
        BoundaryMode::Wrap,
        BoundaryMode::GridConstant,
    ];
    let img = image(9, 13);
    for order in 0..=5usize {
        for mode in modes {
            let o = InterpOptions {
                order,
                mode,
                cval: 0.75,
                prefilter: true,
            };
            // shift: output (i, j) takes the input at (i - 2.5, j + 1.5)
            let got = shift(&img, &[2.5, -1.5], &o).expect("shift");
            let rows: Vec<f64> = (0..9).map(|i| i as f64 - 2.5).collect();
            let cols: Vec<f64> = (0..13).map(|j| j as f64 + 1.5).collect();
            let want = map_coordinates(&img, &coordinates(&rows, &cols), &o).expect("map");
            same(&got, &want, &format!("shift order {order} {mode:?}"));
            // zoom: the grid of corners aligned
            let zoomed = zoom(&img, &[1.7, 2.2], &o, false).expect("zoom");
            let (oh, ow) = (zoomed.shape()[0], zoomed.shape()[1]);
            let rows: Vec<f64> = (0..oh)
                .map(|i| i as f64 * (8.0 / (oh as f64 - 1.0)))
                .collect();
            let cols: Vec<f64> = (0..ow)
                .map(|j| j as f64 * (12.0 / (ow as f64 - 1.0)))
                .collect();
            let want = map_coordinates(&img, &coordinates(&rows, &cols), &o).expect("map");
            same(&zoomed, &want, &format!("zoom order {order} {mode:?}"));
        }
    }
}
