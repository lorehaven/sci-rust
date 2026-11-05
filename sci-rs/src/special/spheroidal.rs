//! Spheroidal wave functions: the characteristic values `pro_cv`, `obl_cv` and their sequences.
//!
//! The angular equation `(1 - x^2) S'' - 2 x S' + (lambda -/+ c^2 x^2 - m^2 / (1 - x^2)) S = 0` (prolate with
//! `-`, oblate with `+`) is expanded in associated Legendre functions `P^m_(m+r)`, which turns it into a
//! tridiagonal eigenvalue problem per parity of `r`; the characteristic value of degree `n` is the
//! `(n - m) / 2`-th smallest eigenvalue of the block whose parity matches `n - m`.

use num_rs::ndarray::NdArray;

use crate::linalg::{Select, eigh_tridiagonal};

/// The `(n - m) / 2`-th smallest eigenvalue of the tridiagonal block of parity `(n - m) % 2`; `sigma` is `+1`
/// for prolate and `-1` for oblate functions.
fn cv(m: i64, n: i64, c: f64, sigma: f64) -> f64 {
    if m < 0 || n < m || c.is_nan() {
        return f64::NAN;
    }
    let c = c.max(0.0);
    let parity = (n - m) % 2;
    let size = ((n - m) / 2) as usize + 40 + c.abs().ceil() as usize;
    let c2 = sigma * c * c;
    let ls: Vec<f64> = (0..size)
        .map(|i| (m + parity + 2 * i as i64) as f64)
        .collect();
    let mf = m as f64;
    let diag: Vec<f64> = ls
        .iter()
        .map(|&l| {
            l * (l + 1.0)
                + c2 * (2.0 * l * (l + 1.0) - 2.0 * mf * mf - 1.0)
                    / ((2.0 * l - 1.0) * (2.0 * l + 3.0))
        })
        .collect();
    // the product of the two off-diagonal entries between rows l and l + 2 (the matrix is not symmetric)
    let off: Vec<f64> = ls[..size - 1]
        .iter()
        .map(|&l| {
            let up = (l + 2.0 + mf) * (l + 1.0 + mf) / ((2.0 * l + 3.0) * (2.0 * l + 5.0));
            let down = (l + 2.0 - mf - 1.0) * (l + 2.0 - mf) / ((2.0 * l + 1.0) * (2.0 * l + 3.0));
            (c2 * c2 * up * down).sqrt()
        })
        .collect();
    let (Ok(d), Ok(e)) = (
        NdArray::from_vec(diag, &[size]),
        NdArray::from_vec(off, &[size - 1]),
    ) else {
        return f64::NAN;
    };
    let k = ((n - m) / 2) as usize;
    eigh_tridiagonal(&d, &e, false, Select::Index(k, k), 0.0)
        .map_or(f64::NAN, |(w, _)| w.to_vec()[0])
}

/// `scipy.special.pro_cv(m, n, c)`: the characteristic value of the prolate spheroidal function of order `m`
/// and degree `n`.
#[must_use]
pub fn pro_cv(m: i64, n: i64, c: f64) -> f64 {
    cv(m, n, c, 1.0)
}

/// `scipy.special.obl_cv(m, n, c)`: the characteristic value of the oblate spheroidal function.
///
/// SciPy returns `n (n + 1)` for a negative `c`; the value depends on `c^2` only here.
#[must_use]
pub fn obl_cv(m: i64, n: i64, c: f64) -> f64 {
    cv(m, n, c, -1.0)
}

/// `scipy.special.pro_cv_seq(m, n, c)`: the prolate characteristic values of the degrees `m` to `n` (empty
/// unless `0 <= m <= n`).
#[must_use]
pub fn pro_cv_seq(m: i64, n: i64, c: f64) -> Vec<f64> {
    (m..=n).map(|k| cv(m, k, c, 1.0)).collect()
}

/// `scipy.special.obl_cv_seq(m, n, c)`: the oblate characteristic values of the degrees `m` to `n`.
#[must_use]
pub fn obl_cv_seq(m: i64, n: i64, c: f64) -> Vec<f64> {
    (m..=n).map(|k| cv(m, k, c, -1.0)).collect()
}

/// The tridiagonal matrix of the Legendre expansion: its rows are the degrees `l = m + parity + 2 i`.
fn matrix(
    m: i64,
    n: i64,
    c: f64,
    sigma: f64,
    size: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let parity = (n - m) % 2;
    let c2 = sigma * c * c;
    let mf = m as f64;
    let ls: Vec<f64> = (0..size)
        .map(|i| (m + parity + 2 * i as i64) as f64)
        .collect();
    let diag = ls
        .iter()
        .map(|&l| {
            l * (l + 1.0)
                + c2 * (2.0 * l * (l + 1.0) - 2.0 * mf * mf - 1.0)
                    / ((2.0 * l - 1.0) * (2.0 * l + 3.0))
        })
        .collect();
    let upper = ls[..size - 1]
        .iter()
        .map(|&l| c2 * (l + 2.0 + mf) * (l + 1.0 + mf) / ((2.0 * l + 3.0) * (2.0 * l + 5.0)))
        .collect();
    let lower = ls[1..]
        .iter()
        .map(|&l| c2 * (l - mf - 1.0) * (l - mf) / ((2.0 * l - 3.0) * (2.0 * l - 1.0)))
        .collect();
    (ls, diag, upper, lower)
}

/// The degrees `l` and the coefficients `d_l` of the angular function: the eigenvector whose eigenvalue is
/// the `(n - m) / 2`-th smallest (`lambda = None`) or closest to `lambda`.
fn expansion(
    m: i64,
    n: i64,
    c: f64,
    sigma: f64,
    lambda: Option<f64>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let size = ((n - m) / 2) as usize + 40 + c.ceil() as usize;
    let (ls, diag, upper, lower) = matrix(m, n, c, sigma, size);
    let mut a = vec![0.0; size * size];
    for i in 0..size {
        a[i * size + i] = diag[i];
        if i + 1 < size {
            a[i * size + i + 1] = upper[i];
            a[(i + 1) * size + i] = lower[i];
        }
    }
    let eig = crate::linalg::eig(&NdArray::from_vec(a, &[size, size]).ok()?).ok()?;
    let values = eig.values.to_vec();
    let vectors = eig.vectors.to_vec();
    let col = match lambda {
        Some(l) => (0..size).min_by(|&x, &y| {
            (values[x].re - l)
                .abs()
                .total_cmp(&(values[y].re - l).abs())
        })?,
        None => {
            let mut order: Vec<usize> = (0..size).collect();
            order.sort_by(|&x, &y| values[x].re.total_cmp(&values[y].re));
            order[((n - m) / 2) as usize]
        }
    };
    Some((ls, (0..size).map(|i| vectors[i * size + col].re).collect()))
}

/// `P^m_l(x)` for `l = m..=lmax` by the upward recurrence (stable for `|x| < 1`), without the
/// Condon-Shortley phase.
fn legendre_all(m: i64, lmax: usize, x: f64) -> Vec<f64> {
    let m = m as usize;
    let mut p = vec![0.0; lmax + 2];
    let mut pmm = 1.0;
    let s = (1.0 - x * x).sqrt();
    for k in 1..=m {
        pmm *= (2 * k - 1) as f64 * s;
    }
    p[m] = pmm;
    p[m + 1] = x * (2 * m + 1) as f64 * pmm;
    for l in (m + 1)..=lmax {
        p[l + 1] = ((2 * l + 1) as f64 * x * p[l] - (l + m) as f64 * p[l - 1]) / (l - m + 1) as f64;
    }
    p
}

/// `P^m_l(x)` and its derivative for the degree `l`, from the table of [`legendre_all`].
fn legendre_pair(table: &[f64], m: i64, l: usize, x: f64) -> (f64, f64) {
    let (p, p1) = (table[l], table[l + 1]);
    // (1 - x^2) dP_l^m/dx = (l + 1) x P_l^m - (l - m + 1) P_{l+1}^m
    (
        p,
        ((l + 1) as f64 * x * p - (l as i64 - m + 1) as f64 * p1) / (1.0 - x * x),
    )
}

/// The angular function and its derivative, normalised so that `S(0) = P^m_n(0)` (even `n - m`) or
/// `S'(0) = P^m_n'(0)` (odd `n - m`) as in Flammer's tables, without the Condon-Shortley phase.
fn angular(m: i64, n: i64, c: f64, x: f64, sigma: f64, lambda: Option<f64>) -> (f64, f64) {
    if m < 0 || n < m || x.is_nan() || x.abs() >= 1.0 || c.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let c = c.max(0.0);
    let Some((ls, d)) = expansion(m, n, c, sigma, lambda) else {
        return (f64::NAN, f64::NAN);
    };
    let lmax = ls
        .last()
        .map_or(n as usize, |&l| l as usize)
        .max(n as usize);
    let at = |x: f64| -> (f64, f64) {
        let table = legendre_all(m, lmax, x);
        ls.iter().zip(&d).fold((0.0, 0.0), |(s, ds), (&l, &dl)| {
            let (p, dp) = legendre_pair(&table, m, l as usize, x);
            (s + dl * p, ds + dl * dp)
        })
    };
    let (s0, ds0) = at(0.0);
    let (p0, dp0) = legendre_pair(&legendre_all(m, lmax, 0.0), m, n as usize, 0.0);
    let scale = if (n - m) % 2 == 0 { p0 / s0 } else { dp0 / ds0 };
    let (v, dv) = at(x);
    (scale * v, scale * dv)
}

/// `scipy.special.pro_ang1(m, n, c, x)`: the prolate angular function of the first kind and its derivative.
#[must_use]
pub fn pro_ang1(m: i64, n: i64, c: f64, x: f64) -> (f64, f64) {
    angular(m, n, c, x, 1.0, None)
}

/// `scipy.special.obl_ang1(m, n, c, x)`: the oblate angular function of the first kind and its derivative.
#[must_use]
pub fn obl_ang1(m: i64, n: i64, c: f64, x: f64) -> (f64, f64) {
    angular(m, n, c, x, -1.0, None)
}

/// `scipy.special.pro_ang1_cv(m, n, c, cv, x)`: [`pro_ang1`] for a given characteristic value.
#[must_use]
pub fn pro_ang1_cv(m: i64, n: i64, c: f64, cv: f64, x: f64) -> (f64, f64) {
    angular(m, n, c, x, 1.0, Some(cv))
}

/// `scipy.special.obl_ang1_cv(m, n, c, cv, x)`: [`obl_ang1`] for a given characteristic value.
#[must_use]
pub fn obl_ang1_cv(m: i64, n: i64, c: f64, cv: f64, x: f64) -> (f64, f64) {
    angular(m, n, c, x, -1.0, Some(cv))
}

/// The radial function of the first kind and its derivative in `xi` (Flammer 4.1.5 and 4.2.5): a series of
/// spherical Bessel functions with the Legendre-expansion coefficients; the normalisation of those cancels.
fn radial(
    m: i64,
    n: i64,
    c: f64,
    xi: f64,
    prolate: bool,
    lambda: Option<f64>,
    second: bool,
) -> (f64, f64) {
    const NAN: (f64, f64) = (f64::NAN, f64::NAN);
    if m < 0 || n < m || c.is_nan() || xi.is_nan() || (prolate && xi <= 1.0) || xi < 0.0 {
        return NAN;
    }
    if c == 0.0 {
        return if second { NAN } else { (0.0, 0.0) };
    }
    let sigma = if prolate { 1.0 } else { -1.0 };
    let Some((ls, d)) = expansion(m, n, c, sigma, lambda) else {
        return NAN;
    };
    let mf = m as f64;
    let (mut num, mut dnum, mut den) = (0.0, 0.0, 0.0);
    // g_r = (2m + r)! / r!
    let mut g = 1.0;
    let first_r = ls[0] as i64 - m;
    for r in 1..=first_r {
        g *= (2 * m + r) as f64 / r as f64;
    }
    let x = c * xi;
    for (i, (&l, &dl)) in ls.iter().zip(&d).enumerate() {
        let r = l as i64 - m;
        if i > 0 {
            g *= (2 * m + r - 1) as f64 / (r - 1) as f64 * (2 * m + r) as f64 / r as f64;
        }
        let k = l as i32;
        let bes = |kk: i32, xx: f64| {
            if second {
                super::bessel::spherical_yn(kk, xx)
            } else {
                super::bessel::spherical_jn(kk, xx)
            }
        };
        let jk = bes(k, x);
        let djk = if x == 0.0 {
            if k == 1 { 1.0 / 3.0 } else { 0.0 }
        } else if k == 0 {
            -bes(1, x)
        } else {
            bes(k - 1, x) - f64::from(k + 1) / x * jk
        };
        let sign = if prolate {
            // i^(r + m - n) is real: (-1)^((r + m - n) / 2)
            if ((r + m - n) / 2) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        } else if ((r - (n - m)) / 2) % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        num += sign * g * dl * jk;
        dnum += sign * g * dl * c * djk;
        den += g * dl;
    }
    let f = if prolate {
        (1.0 - 1.0 / (xi * xi)).powf(mf / 2.0)
    } else {
        (1.0 + 1.0 / (xi * xi)).powf(mf / 2.0)
    };
    let dlogf = if m == 0 {
        0.0
    } else if prolate {
        mf / (xi * (xi * xi - 1.0))
    } else {
        -mf / (xi * (xi * xi + 1.0))
    };
    (f * num / den, f * (dlogf * num + dnum) / den)
}

/// `scipy.special.pro_rad1(m, n, c, x)`: the prolate radial function of the first kind (`x > 1`) and its derivative.
#[must_use]
pub fn pro_rad1(m: i64, n: i64, c: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, true, None, false)
}

/// `scipy.special.obl_rad1(m, n, c, x)`: the oblate radial function of the first kind (`x >= 0`) and its derivative.
#[must_use]
pub fn obl_rad1(m: i64, n: i64, c: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, false, None, false)
}

/// `scipy.special.pro_rad1_cv(m, n, c, cv, x)`: [`pro_rad1`] for a given characteristic value.
#[must_use]
pub fn pro_rad1_cv(m: i64, n: i64, c: f64, cv: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, true, Some(cv), false)
}

/// `scipy.special.obl_rad1_cv(m, n, c, cv, x)`: [`obl_rad1`] for a given characteristic value.
#[must_use]
pub fn obl_rad1_cv(m: i64, n: i64, c: f64, cv: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, false, Some(cv), false)
}

/// `scipy.special.pro_rad2(m, n, c, x)`: the prolate radial function of the second kind (`x > 1`) and its derivative.
///
/// Computed from the spherical Neumann series of Flammer's formula 4.1.6; SciPy's Fortran switches to other expansions
/// near `x = 1`, where its values are not reliable (its Wronskian with `pro_rad1` is off by up to 20% for `x` below about
/// 1.5), so the two agree for larger `x`.
#[must_use]
pub fn pro_rad2(m: i64, n: i64, c: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, true, None, true)
}

/// `scipy.special.obl_rad2(m, n, c, x)`: the oblate radial function of the second kind (`x >= 0`) and its derivative;
/// see [`pro_rad2`] for the range of agreement with SciPy.
#[must_use]
pub fn obl_rad2(m: i64, n: i64, c: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, false, None, true)
}

/// `scipy.special.pro_rad2_cv(m, n, c, cv, x)`: [`pro_rad2`] for a given characteristic value.
#[must_use]
pub fn pro_rad2_cv(m: i64, n: i64, c: f64, cv: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, true, Some(cv), true)
}

/// `scipy.special.obl_rad2_cv(m, n, c, cv, x)`: [`obl_rad2`] for a given characteristic value.
#[must_use]
pub fn obl_rad2_cv(m: i64, n: i64, c: f64, cv: f64, x: f64) -> (f64, f64) {
    radial(m, n, c, x, false, Some(cv), true)
}
