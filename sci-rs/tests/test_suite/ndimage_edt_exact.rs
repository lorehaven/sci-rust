//! `distance_transform_edt` is the separable (one pass per axis) algorithm; this checks it against the definition, every point
//! against every zero, which it must equal exactly: the squared distances are integers.

use num_rs::ndarray::NdArray;
use sci_rs::ndimage::distance_transform_edt;

fn brute(shape: &[usize], data: &[f64]) -> Vec<f64> {
    let strides: Vec<usize> = (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect();
    let coord = |f: usize| -> Vec<f64> {
        (0..shape.len())
            .map(|d| ((f / strides[d]) % shape[d]) as f64)
            .collect()
    };
    let zeros: Vec<Vec<f64>> = (0..data.len())
        .filter(|&f| data[f] == 0.0)
        .map(coord)
        .collect();
    (0..data.len())
        .map(|f| {
            let p = coord(f);
            zeros
                .iter()
                .map(|z| p.iter().zip(z).map(|(a, b)| (a - b) * (a - b)).sum::<f64>())
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .collect()
}

#[test]
fn separable_transform_equals_the_definition() {
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for shape in [
        vec![12],
        vec![1, 10],
        vec![7, 9],
        vec![16, 3],
        vec![5, 6, 4],
        vec![2, 3, 4, 5],
    ] {
        for zeros_per_hundred in [0_u64, 3, 30, 90, 100] {
            let n: usize = shape.iter().product();
            let data: Vec<f64> = (0..n)
                .map(|_| {
                    if next() % 100 < zeros_per_hundred {
                        0.0
                    } else {
                        1.0 + (next() % 5) as f64
                    }
                })
                .collect();
            let got = distance_transform_edt(&NdArray::from_vec(data.clone(), &shape).unwrap())
                .unwrap()
                .to_vec();
            assert_eq!(
                got,
                brute(&shape, &data),
                "shape {shape:?}, {zeros_per_hundred}% zeros"
            );
        }
    }
}
