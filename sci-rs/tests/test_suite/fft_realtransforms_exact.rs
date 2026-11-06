//! The batched cosine and sine transforms against their definitions (O(n^2) sums), for lengths below and above the size where the
//! twiddle tables are built from two small tables, along both axes of a matrix.

use num_rs::fft::Norm;
use num_rs::ndarray::NdArray;
use sci_rs::fft;
use std::f64::consts::PI;

fn definition(cos: bool, ty: usize, x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    (0..n)
        .map(|k| {
            let kf = k as f64;
            let mut s = 0.0;
            for (i, &v) in x.iter().enumerate() {
                let m = i as f64;
                let t = match (cos, ty) {
                    (true, 1) => {
                        if i == 0 || i == n - 1 {
                            v * if i == 0 || k % 2 == 0 { 1.0 } else { -1.0 }
                        } else {
                            2.0 * v * (PI * kf * m / (nf - 1.0)).cos()
                        }
                    }
                    (true, 2) => 2.0 * v * (PI * kf * (2.0 * m + 1.0) / (2.0 * nf)).cos(),
                    (true, 3) => {
                        if i == 0 {
                            v
                        } else {
                            2.0 * v * (PI * (2.0 * kf + 1.0) * m / (2.0 * nf)).cos()
                        }
                    }
                    (true, _) => {
                        2.0 * v * (PI * (2.0 * kf + 1.0) * (2.0 * m + 1.0) / (4.0 * nf)).cos()
                    }
                    (false, 1) => 2.0 * v * (PI * (kf + 1.0) * (m + 1.0) / (nf + 1.0)).sin(),
                    (false, 2) => 2.0 * v * (PI * (kf + 1.0) * (2.0 * m + 1.0) / (2.0 * nf)).sin(),
                    (false, 3) => {
                        if i == n - 1 {
                            v * if k % 2 == 0 { 1.0 } else { -1.0 }
                        } else {
                            2.0 * v * (PI * (2.0 * kf + 1.0) * (m + 1.0) / (2.0 * nf)).sin()
                        }
                    }
                    (false, _) => {
                        2.0 * v * (PI * (2.0 * kf + 1.0) * (2.0 * m + 1.0) / (4.0 * nf)).sin()
                    }
                };
                s += t;
            }
            s
        })
        .collect()
}

fn data(len: usize, salt: usize) -> Vec<f64> {
    (0..len)
        .map(|i| ((i * 37 + salt * 11) % 23) as f64 * 0.37 - 3.1 + (i as f64).sin())
        .collect()
}

#[test]
fn every_type_equals_its_definition_along_both_axes() {
    for &n in &[2usize, 3, 4, 5, 8, 9, 16, 33, 64, 65, 100, 127, 130] {
        let rows = 3;
        let x = data(rows * n, n);
        let a = NdArray::from_vec(x.clone(), &[rows, n]).expect("shape");
        // the transpose, for the lanes along axis 0
        let t: Vec<f64> = (0..n * rows)
            .map(|i| x[(i % rows) * n + i / rows])
            .collect();
        let at = NdArray::from_vec(t, &[n, rows]).expect("shape");
        for cos in [true, false] {
            for ty in 1..=4usize {
                if cos && ty == 1 && n < 2 {
                    continue;
                }
                let (got, got_t) = if cos {
                    (
                        fft::dct(&a, ty, -1, Norm::Backward),
                        fft::dct(&at, ty, 0, Norm::Backward),
                    )
                } else {
                    (
                        fft::dst(&a, ty, -1, Norm::Backward),
                        fft::dst(&at, ty, 0, Norm::Backward),
                    )
                };
                let (got, got_t) = (
                    got.expect("transform").to_vec(),
                    got_t.expect("transform").to_vec(),
                );
                for r in 0..rows {
                    let want = definition(cos, ty, &x[r * n..(r + 1) * n]);
                    let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                    for k in 0..n {
                        let (g, gt) = (got[r * n + k], got_t[k * rows + r]);
                        assert!(
                            (g - want[k]).abs() < 1e-11 * scale,
                            "cos={cos} type {ty} n={n} row {r} k={k}: {g} vs {}",
                            want[k]
                        );
                        assert!(
                            (gt - want[k]).abs() < 1e-11 * scale,
                            "axis 0: cos={cos} type {ty} n={n} k={k}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn inverse_undoes_forward_for_every_type_and_norm() {
    for &n in &[2usize, 5, 8, 64, 99, 128] {
        let x = NdArray::from_vec(data(4 * n, 3), &[4, n]).expect("shape");
        for ty in 1..=4usize {
            for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
                let y = fft::dct(&x, ty, -1, norm).expect("dct");
                let back = fft::idct(&y, ty, -1, norm).expect("idct").to_vec();
                let z = fft::dst(&x, ty, -1, norm).expect("dst");
                let back_s = fft::idst(&z, ty, -1, norm).expect("idst").to_vec();
                for (i, v) in x.to_vec().iter().enumerate() {
                    assert!((back[i] - v).abs() < 1e-11, "dct type {ty} n={n} {norm:?}");
                    assert!(
                        (back_s[i] - v).abs() < 1e-11,
                        "dst type {ty} n={n} {norm:?}"
                    );
                }
            }
        }
    }
}
