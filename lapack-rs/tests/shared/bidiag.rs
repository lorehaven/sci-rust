//! Dense helpers for the bidiagonal-reduction tests (`orgbr`, `ormbr`,
//! `gebrd`): matrices are `Vec<Vec<Complex<f64>>>`, so one set of checks
//! serves real and complex routines alike.

use fortran_array::prelude::*;
use num_core::complex::Complex;

pub type C = Complex<f64>;
pub type Mat = Vec<Vec<C>>;

pub fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 33) as f64) / f64::from(1u32 << 31) * 2.0 - 1.0
}

pub fn random(m: usize, n: usize, seed: u64, cplx: bool) -> Mat {
    let mut s = seed;
    (0..m)
        .map(|_| {
            (0..n)
                .map(|_| C::new(lcg(&mut s), if cplx { lcg(&mut s) } else { 0.0 }))
                .collect()
        })
        .collect()
}

pub fn mul(x: &Mat, y: &Mat) -> Mat {
    let (r, k, c) = (x.len(), y.len(), y[0].len());
    let mut o = vec![vec![C::new(0.0, 0.0); c]; r];
    for i in 0..r {
        for j in 0..c {
            for l in 0..k {
                o[i][j] += x[i][l] * y[l][j];
            }
        }
    }
    o
}

pub fn adjoint(x: &Mat) -> Mat {
    (0..x[0].len())
        .map(|j| x.iter().map(|row| row[j].conj()).collect())
        .collect()
}

pub fn max_diff(x: &Mat, y: &Mat) -> f64 {
    x.iter()
        .zip(y)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(p, q)| (p - q).norm()))
        .fold(0.0, f64::max)
}

/// Column-major flattening, truncated or zero-padded into a `ld x cols` buffer (`ld >= rows`).
pub fn colmajor_padded(a: &Mat, ld: usize, cols: usize) -> Vec<C> {
    let mut out = vec![C::new(0.0, 0.0); ld * cols];
    for (i, row) in a.iter().enumerate() {
        for (j, v) in row.iter().enumerate().take(cols) {
            if i < ld {
                out[j * ld + i] = *v;
            }
        }
    }
    out
}

pub fn real_parts(v: &[C]) -> Vec<f64> {
    v.iter().map(|z| z.re).collect()
}

pub fn from_fortran<T: Number>(
    a: &FortranArray<T>,
    rows: usize,
    cols: usize,
    ld: usize,
    conv: impl Fn(T) -> C,
) -> Mat {
    let d = a.get_data();
    (0..rows)
        .map(|i| (0..cols).map(|j| conv(d[j * ld + i])).collect())
        .collect()
}

/// The bidiagonal `B` (m x n) from `d`/`e`: upper if `m >= n`, else lower.
pub fn bidiagonal(m: usize, n: usize, d: &[f64], e: &[f64]) -> Mat {
    let mut b = vec![vec![C::new(0.0, 0.0); n]; m];
    for i in 0..m.min(n) {
        b[i][i] = C::new(d[i], 0.0);
    }
    for i in 0..m.min(n).saturating_sub(1) {
        if m >= n {
            b[i][i + 1] = C::new(e[i], 0.0);
        } else {
            b[i + 1][i] = C::new(e[i], 0.0);
        }
    }
    // m > n: last column has no super-diagonal; m < n: last row has none.
    b
}
