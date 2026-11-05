//! Mathieu characteristic values `mathieu_a` and `mathieu_b`.

use num_rs::ndarray::NdArray;

use crate::linalg::{Select, eigh_tridiagonal, eigvalsh_tridiagonal};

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

/// The eigenvector of the `index`-th recurrence matrix (see `characteristic`), normalised to unit length.
fn coefficients(index: usize, q: f64, shift: f64, first: f64, corner: f64) -> Vec<f64> {
    let n = index + 40 + (q.abs().sqrt() * 4.0) as usize;
    let mut d: Vec<f64> = (0..n).map(|k| (shift + 2.0 * k as f64).powi(2)).collect();
    d[0] = first;
    let mut e = vec![q; n - 1];
    e[0] = corner;
    let (Ok(dd), Ok(ee)) = (NdArray::from_vec(d, &[n]), NdArray::from_vec(e, &[n - 1])) else {
        return Vec::new();
    };
    match eigh_tridiagonal(&dd, &ee, true, Select::Index(index, index), 0.0) {
        Ok((_, Some(v))) => v.to_vec(),
        _ => Vec::new(),
    }
}

/// A Fourier series `sum c_k f((w0 + 2k) x)` and its derivative in `x`, with `f` the cosine or the sine.
fn series(c: &[f64], w0: f64, x: f64, first_scale: f64, cosine: bool) -> (f64, f64) {
    let (mut v, mut dv) = (0.0, 0.0);
    for (k, &ck) in c.iter().enumerate() {
        let w = w0 + 2.0 * k as f64;
        let a = ck * if k == 0 { first_scale } else { 1.0 };
        if cosine {
            v += a * (w * x).cos();
            dv -= a * w * (w * x).sin();
        } else {
            v += a * (w * x).sin();
            dv += a * w * (w * x).cos();
        }
    }
    (v, dv)
}

/// `mathieu_cem(m, q, x)`: the even Mathieu function `ce_m(x, q)` for `x` in degrees, and its derivative with respect to the
/// angle in radians, normalised so that the mean square over a period is 1/2 and `ce_m(0) > 0` (`NaN`s for invalid `m` or `q`).
#[must_use]
pub fn mathieu_cem(m: f64, q: f64, x: f64) -> (f64, f64) {
    if m < 0.0 || m.fract() != 0.0 || !q.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mi = m as usize;
    let xr = x.to_radians();
    let eval = |c: &[f64]| {
        if mi.is_multiple_of(2) {
            series(c, 0.0, xr, std::f64::consts::FRAC_1_SQRT_2, true)
        } else {
            series(c, 1.0, xr, 1.0, true)
        }
    };
    let c = if mi.is_multiple_of(2) {
        coefficients(mi / 2, q, 0.0, 0.0, 2.0_f64.sqrt() * q)
    } else {
        coefficients(mi / 2, q, 1.0, 1.0 + q, q)
    };
    if c.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    // the sign that makes ce_m(0) positive
    let sign = if eval_at_zero(&c, mi) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let (v, dv) = eval(&c);
    (sign * v, sign * dv)
}

fn eval_at_zero(c: &[f64], m: usize) -> f64 {
    if m.is_multiple_of(2) {
        series(c, 0.0, 0.0, std::f64::consts::FRAC_1_SQRT_2, true).0
    } else {
        series(c, 1.0, 0.0, 1.0, true).0
    }
}

/// `mathieu_sem(m, q, x)`: the odd Mathieu function `se_m(x, q)` for `x` in degrees, and its derivative with respect to the angle in
/// radians, with `se_m'(0) > 0` (`NaN`s unless `m >= 1` is an integer).
#[must_use]
pub fn mathieu_sem(m: f64, q: f64, x: f64) -> (f64, f64) {
    if m < 1.0 || m.fract() != 0.0 || !q.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mi = m as usize;
    let xr = x.to_radians();
    let (c, w0) = if mi.is_multiple_of(2) {
        (coefficients(mi / 2 - 1, q, 2.0, 4.0, q), 2.0)
    } else {
        (coefficients(mi / 2, q, 1.0, 1.0 - q, q), 1.0)
    };
    if c.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let slope0 = series(&c, w0, 0.0, 1.0, false).1;
    let sign = if slope0 < 0.0 { -1.0 } else { 1.0 };
    let (v, dv) = series(&c, w0, xr, 1.0, false);
    (sign * v, sign * dv)
}

/// The number of Fourier coefficients SciPy returns for order `m` at `q`.
fn coefficient_count(m: usize, q: f64) -> usize {
    let sq = q.sqrt();
    let qm = if q <= 1.0 {
        7.5 + 56.1 * sq - 134.7 * q + 90.7 * q * sq
    } else {
        17.0 + 3.1 * sq - 0.126 * q + 0.0037 * q * sq
    };
    (qm + 0.5 * m as f64) as usize
}

/// The Fourier coefficients of `ce_m` (`sine = false`) or `se_m` (`sine = true`), as SciPy returns them, or `None` for an invalid
/// argument.
fn fourier_coefficients(m: f64, q: f64, sine: bool) -> Option<Vec<f64>> {
    if m < 0.0 || m.fract() != 0.0 || q < 0.0 || !q.is_finite() || (sine && m < 1.0) {
        return None;
    }
    let mi = m as usize;
    let km = coefficient_count(mi, q);
    let even = mi.is_multiple_of(2);
    let mut c = match (sine, even) {
        (false, true) => coefficients(mi / 2, q, 0.0, 0.0, 2.0_f64.sqrt() * q),
        (false, false) => coefficients(mi / 2, q, 1.0, 1.0 + q, q),
        (true, true) => coefficients(mi / 2 - 1, q, 2.0, 4.0, q),
        (true, false) => coefficients(mi / 2, q, 1.0, 1.0 - q, q),
    };
    if c.is_empty() {
        return None;
    }
    // the sign that makes ce_m(0) > 0, or se_m'(0) > 0
    let lead = if sine && even {
        2.0
    } else if sine || !even {
        1.0
    } else {
        0.0
    };
    let anchor = if sine {
        c.iter()
            .enumerate()
            .map(|(k, v)| (lead + 2.0 * k as f64) * v)
            .sum::<f64>()
    } else if even {
        c[0] * std::f64::consts::FRAC_1_SQRT_2 + c[1..].iter().sum::<f64>()
    } else {
        c.iter().sum::<f64>()
    };
    if anchor < 0.0 {
        c.iter_mut().for_each(|v| *v = -*v);
    }
    if !sine && even {
        c[0] *= std::f64::consts::FRAC_1_SQRT_2;
    }
    c.resize(km, 0.0);
    Some(c)
}

/// `mathieu_even_coef(m, q)`: the Fourier coefficients of the even Mathieu function `ce_m(x, q)` (`None` for negative or non-integer
/// `m`, or negative `q`), as many as SciPy returns.
#[must_use]
pub fn mathieu_even_coef(m: f64, q: f64) -> Option<Vec<f64>> {
    fourier_coefficients(m, q, false)
}

/// `mathieu_odd_coef(m, q)`: the Fourier coefficients of the odd Mathieu function `se_m(x, q)` (`None` unless `m >= 1` is an
/// integer and `q >= 0`), as many as SciPy returns.
#[must_use]
pub fn mathieu_odd_coef(m: f64, q: f64) -> Option<Vec<f64>> {
    fourier_coefficients(m, q, true)
}

/// Which radial Mathieu function [`radial_mathieu`] evaluates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Radial {
    Cem1,
    Cem2,
    Sem1,
    Sem2,
}

/// The radial Mathieu functions through the Bessel-product expansions of DLMF 28.24 with the
/// normalisation `(-1)^n / A_0` of SciPy's Fortran: value and derivative in `x`.
fn radial_mathieu(kind: Radial, m: f64, q: f64, x: f64) -> (f64, f64) {
    const NAN: (f64, f64) = (f64::NAN, f64::NAN);
    let cosine = matches!(kind, Radial::Cem1 | Radial::Cem2);
    let first_kind = matches!(kind, Radial::Cem1 | Radial::Sem1);
    if !(m >= 0.0 && m == m.floor() && q >= 0.0)
        || x.is_nan()
        || (!cosine && m < 1.0)
        || (cosine && q == 0.0)
    {
        return NAN;
    }
    if q == 0.0 {
        // SciPy's Fortran gives these sentinels for the degenerate `q = 0` sine functions
        return if first_kind {
            (0.0, 0.0)
        } else {
            (-1e300, 0.0)
        };
    }
    let Some(coef) = fourier_coefficients(m, q, !cosine) else {
        return NAN;
    };
    let mi = m as i64;
    let odd = mi % 2 == 1;
    let (v1, v2) = (q.sqrt() * (-x).exp(), q.sqrt() * x.exp());
    // (value, derivative in its argument) of J_k or Y_k
    let bessel = |outer: bool, k: i64, v: f64| -> (f64, f64) {
        let f = |k: i64, v: f64| {
            if outer && !first_kind {
                super::bessel::yn(k as i32, v)
            } else {
                super::bessel::jn(k as i32, v)
            }
        };
        let d = if k == 0 {
            -f(1, v)
        } else {
            0.5 * (f(k - 1, v) - f(k + 1, v))
        };
        (f(k, v), d)
    };
    // d/dx [A_a(v1) B_b(v2)] where v1' = -v1 and v2' = v2
    let product = |a: i64, b: i64| -> (f64, f64) {
        let (ja, dja) = bessel(false, a, v1);
        let (fb, dfb) = bessel(true, b, v2);
        (ja * fb, -v1 * dja * fb + v2 * ja * dfb)
    };
    let (mut val, mut der) = (0.0, 0.0);
    for (k, &a) in coef.iter().enumerate() {
        let k = k as i64;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let (pv, pd) = match (cosine, odd) {
            (true, false) => product(k, k),
            (true, true) => {
                let (a1, a2) = (product(k, k + 1), product(k + 1, k));
                (a1.0 + a2.0, a1.1 + a2.1)
            }
            (false, true) => {
                let (a1, a2) = (product(k, k + 1), product(k + 1, k));
                (a1.0 - a2.0, a1.1 - a2.1)
            }
            (false, false) => {
                let (a1, a2) = (product(k, k + 2), product(k + 2, k));
                (a1.0 - a2.0, a1.1 - a2.1)
            }
        };
        val += sign * a * pv;
        der += sign * a * pd;
    }
    let n = if cosine { mi / 2 } else { (mi - 1) / 2 };
    let norm = (if n % 2 == 0 { 1.0 } else { -1.0 }) / coef[0];
    (norm * val, norm * der)
}

/// `mathieu_modcem1(m, q, x)`: the radial Mathieu function `Mc^(1)_m(x, q)` of the first kind and its derivative in `x`.
#[must_use]
pub fn mathieu_modcem1(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial_mathieu(Radial::Cem1, m, q, x)
}

/// `mathieu_modcem2(m, q, x)`: the radial Mathieu function `Mc^(2)_m(x, q)` of the second kind and its derivative in `x`.
#[must_use]
pub fn mathieu_modcem2(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial_mathieu(Radial::Cem2, m, q, x)
}

/// `mathieu_modsem1(m, q, x)`: the radial Mathieu function `Ms^(1)_m(x, q)` of the first kind and its derivative in `x`.
#[must_use]
pub fn mathieu_modsem1(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial_mathieu(Radial::Sem1, m, q, x)
}

/// `mathieu_modsem2(m, q, x)`: the radial Mathieu function `Ms^(2)_m(x, q)` of the second kind and its derivative in `x`.
#[must_use]
pub fn mathieu_modsem2(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial_mathieu(Radial::Sem2, m, q, x)
}
