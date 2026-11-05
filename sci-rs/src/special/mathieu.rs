//! Mathieu characteristic values `mathieu_a` and `mathieu_b`.

use num_rs::ndarray::NdArray;

use crate::linalg::{Select, eigvalsh_tridiagonal};

/// The `index`-th (ascending) eigenvalue of the tridiagonal recurrence matrix with diagonal `(first, (s + 2)^2, (s + 4)^2, ...)`
/// where `s` is `shift`, and off-diagonals `q` (`corner` for the first one).
fn characteristic(index: usize, q: f64, shift: f64, first: f64, corner: f64) -> f64 {
    let n = index + 30 + (q.abs().sqrt() * 3.0) as usize;
    let mut d: Vec<f64> = (0..n).map(|k| (shift + 2.0 * k as f64).powi(2)).collect();
    d[0] = first;
    let mut e = vec![q; n - 1];
    e[0] = corner;
    let (Ok(dd), Ok(ee)) = (NdArray::from_vec(d, &[n]), NdArray::from_vec(e, &[n - 1])) else {
        return f64::NAN;
    };
    eigvalsh_tridiagonal(&dd, &ee, Select::Index(index, index), 0.0).map_or(f64::NAN, |v| {
        v.to_vec().first().copied().unwrap_or(f64::NAN)
    })
}

/// `mathieu_a(m, q)`: the characteristic value `a_m(q)` of the even Mathieu functions of order `m` (`NaN` for negative or non-integer `m`).
#[must_use]
pub fn mathieu_a(m: f64, q: f64) -> f64 {
    if m < 0.0 || m.fract() != 0.0 || !q.is_finite() {
        return f64::NAN;
    }
    let m = m as usize;
    if m.is_multiple_of(2) {
        characteristic(m / 2, q, 0.0, 0.0, 2.0_f64.sqrt() * q)
    } else {
        characteristic(m / 2, q, 1.0, 1.0 + q, q)
    }
}

/// `mathieu_b(m, q)`: the characteristic value `b_m(q)` of the odd Mathieu functions of order `m` (`NaN` unless `m >= 1` is an integer).
#[must_use]
pub fn mathieu_b(m: f64, q: f64) -> f64 {
    if m < 1.0 || m.fract() != 0.0 || !q.is_finite() {
        return f64::NAN;
    }
    let m = m as usize;
    if m.is_multiple_of(2) {
        characteristic(m / 2 - 1, q, 2.0, 4.0, q)
    } else {
        characteristic(m / 2, q, 1.0, 1.0 - q, q)
    }
}
