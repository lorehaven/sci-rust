//! `savgol_filter` (interior outputs four at a time) and `sosfilt` (a sample through all sections) against the sums written out, to the bit.

// loops over positions that index several arrays are the plainest way to write a check against the definition
#![allow(clippy::needless_range_loop)]

use sci_rs::signal::{SavgolMode, savgol_coeffs, savgol_filter, sosfilt};

fn signal(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 7919) % 211) as f64 / 31.0 - 3.0 + (i as f64 * 0.1).sin())
        .collect()
}

fn extended(x: &[f64], i: isize, mode: SavgolMode, cval: f64) -> f64 {
    let n = x.len() as isize;
    match mode {
        SavgolMode::Constant => {
            if (0..n).contains(&i) {
                x[i as usize]
            } else {
                cval
            }
        }
        SavgolMode::Nearest => x[i.clamp(0, n - 1) as usize],
        SavgolMode::Wrap => x[i.rem_euclid(n) as usize],
        _ => {
            let period = 2 * (n - 1);
            let mut j = i.rem_euclid(period);
            if j >= n {
                j = period - j;
            }
            x[j as usize]
        }
    }
}

#[test]
fn savgol_filter_equals_the_written_out_sum() {
    for n in [30usize, 31, 64, 101] {
        let x = signal(n);
        for (wl, poly, deriv) in [
            (5usize, 2usize, 0usize),
            (7, 3, 1),
            (11, 3, 0),
            (21, 3, 2),
            (9, 2, 0),
            (8, 3, 0),
        ] {
            if wl > n {
                continue;
            }
            let coeffs = savgol_coeffs(wl, poly, deriv, 0.5, None, true).expect("coeffs");
            let half = wl / 2;
            for mode in [
                SavgolMode::Constant,
                SavgolMode::Nearest,
                SavgolMode::Wrap,
                SavgolMode::Mirror,
            ] {
                let got = savgol_filter(&x, wl, poly, deriv, 0.5, mode, 0.25).expect("savgol");
                for i in 0..n {
                    let mut acc = -0.0_f64;
                    for (k, c) in coeffs.iter().enumerate() {
                        acc +=
                            c * extended(&x, i as isize + half as isize - k as isize, mode, 0.25);
                    }
                    assert_eq!(
                        got[i].to_bits(),
                        acc.to_bits(),
                        "n={n} window={wl} {mode:?} at {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn sosfilt_equals_the_section_by_section_recurrence() {
    let sos = vec![
        [0.2, 0.4, 0.2, 1.0, -0.5, 0.25],
        [1.0, 2.0, 1.0, 1.0, -0.3, 0.1],
        [0.5, -0.2, 0.0, 1.0, 0.1, 0.0],
    ];
    let x = signal(500);
    let zi = [[0.1, -0.2], [0.0, 0.3], [-0.4, 0.05]];
    let (y, zf) = sosfilt(&sos, &x, Some(&zi)).expect("sosfilt");
    // all samples through one section, then the next
    let mut want = x.clone();
    let mut state = zi;
    for (s, st) in sos.iter().zip(state.iter_mut()) {
        for v in &mut want {
            let xi = *v;
            let yi = s[0] * xi + st[0];
            st[0] = s[1] * xi - s[4] * yi + st[1];
            st[1] = s[2] * xi - s[5] * yi;
            *v = yi;
        }
    }
    for (a, b) in y.iter().zip(&want) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(zf.len(), 3);
    for (a, b) in zf.iter().zip(&state) {
        assert_eq!(a[0].to_bits(), b[0].to_bits());
        assert_eq!(a[1].to_bits(), b[1].to_bits());
    }
}

#[test]
fn medfilt_equals_the_sorted_window() {
    use sci_rs::signal::medfilt;
    for n in [1usize, 2, 5, 11, 40, 257] {
        let mut x = signal(n);
        // repeated values and zeros of both signs
        for i in (0..n).step_by(5) {
            x[i] = x[i / 2].round();
        }
        for k in [1usize, 3, 5, 11, 21, 301] {
            let got = medfilt(&x, k).expect("medfilt");
            for i in 0..n {
                let mut w: Vec<f64> = (0..k)
                    .map(|q| {
                        let j = (i + q) as isize - (k / 2) as isize;
                        if j < 0 || j >= n as isize {
                            0.0
                        } else {
                            x[j as usize]
                        }
                    })
                    .collect();
                w.sort_by(f64::total_cmp);
                assert!(
                    got[i] == w[k / 2],
                    "n={n} k={k} at {i}: {} vs {}",
                    got[i],
                    w[k / 2]
                );
            }
        }
    }
    assert!(medfilt(&[1.0, 2.0], 4).is_err());
}

#[test]
fn medfilt2d_equals_the_sorted_window() {
    use sci_rs::signal::medfilt2d;
    for (r, c) in [(1usize, 1usize), (4, 7), (9, 9), (16, 5)] {
        let img: Vec<Vec<f64>> = (0..r)
            .map(|i| {
                (0..c)
                    .map(|j| (((i * 31 + j * 17) % 23) as f64) / 5.0 - 2.0)
                    .collect()
            })
            .collect();
        for (kr, kc) in [(1usize, 1usize), (3, 3), (5, 3), (3, 5), (7, 7)] {
            let got = medfilt2d(&img, (kr, kc)).expect("medfilt2d");
            for i in 0..r {
                for j in 0..c {
                    let mut w = Vec::new();
                    for p in 0..kr {
                        for q in 0..kc {
                            let (ii, jj) = (
                                (i + p) as isize - (kr / 2) as isize,
                                (j + q) as isize - (kc / 2) as isize,
                            );
                            w.push(
                                if ii < 0 || jj < 0 || ii >= r as isize || jj >= c as isize {
                                    0.0
                                } else {
                                    img[ii as usize][jj as usize]
                                },
                            );
                        }
                    }
                    w.sort_by(f64::total_cmp);
                    assert!(
                        got[i][j] == w[kr * kc / 2],
                        "{r}x{c} k={kr}x{kc} at ({i},{j})"
                    );
                }
            }
        }
    }
}

#[test]
fn wiener_equals_the_window_sums() {
    use sci_rs::signal::wiener;
    for n in [3usize, 4, 9, 10, 64, 101] {
        let x = signal(n);
        for size in [1usize, 3, 5, 11] {
            let got = wiener(&x, size, None).expect("wiener");
            let local = |f: &dyn Fn(f64) -> f64| -> Vec<f64> {
                (0..n)
                    .map(|i| {
                        (0..size)
                            .map(|p| {
                                let k = i as isize + p as isize - (size / 2) as isize;
                                if k < 0 || k >= n as isize {
                                    0.0
                                } else {
                                    f(x[k as usize])
                                }
                            })
                            .sum::<f64>()
                            / size as f64
                    })
                    .collect()
            };
            let lmean = local(&|v| v);
            let lvar: Vec<f64> = local(&|v| v * v)
                .iter()
                .zip(&lmean)
                .map(|(s, m)| s - m * m)
                .collect();
            let noise = lvar.iter().sum::<f64>() / n as f64;
            for i in 0..n {
                let want = if lvar[i] < noise {
                    lmean[i]
                } else {
                    (x[i] - lmean[i]) * (1.0 - noise / lvar[i]) + lmean[i]
                };
                assert_eq!(got[i].to_bits(), want.to_bits(), "n={n} size={size} at {i}");
            }
        }
    }
}
