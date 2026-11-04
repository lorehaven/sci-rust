//! `scipy.linalg.logm` and `scipy.linalg.fractional_matrix_power`: inverse scaling and squaring on the complex Schur form
//! (Al-Mohy and Higham 2012; Higham and Lin 2011), as SciPy's `_matfuncs_inv_ssq`. The one-norms of the powers of `T - I` that
//! SciPy estimates (`onenormest`) are computed exactly here, which chooses the same parameters whenever the estimate is exact.

use num_core::Complex;
use num_rs::ndarray::NdArray;

use super::decomp::svdvals;
use super::glue::{finite, lin_alg, square, value_error};
use super::matfuncs2::{MatrixValue, complex_schur, conjugate_by, maybe_real};
use crate::Result;

type C = Complex<f64>;

fn c(re: f64) -> C {
    Complex::new(re, 0.0)
}

fn zero() -> C {
    c(0.0)
}

/// Dense complex matrices, row-major, of order `n`.
fn identity(n: usize) -> Vec<C> {
    let mut d = vec![zero(); n * n];
    for i in 0..n {
        d[i * n + i] = c(1.0);
    }
    d
}

fn matmul(a: &[C], b: &[C], n: usize) -> Vec<C> {
    let mut out = vec![zero(); n * n];
    for i in 0..n {
        for k in 0..n {
            let x = a[i * n + k];
            if x != zero() {
                for j in 0..n {
                    out[i * n + j] += x * b[k * n + j];
                }
            }
        }
    }
    out
}

fn norm1(a: &[C], n: usize) -> f64 {
    (0..n)
        .map(|j| (0..n).map(|i| a[i * n + j].norm()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// `(T - I)^p` norm of order one, to the power `1/p`.
fn m1_power_norm(t: &[C], n: usize, p: usize) -> f64 {
    let mut m1: Vec<C> = t.to_vec();
    for i in 0..n {
        m1[i * n + i] -= c(1.0);
    }
    let mut acc = m1.clone();
    for _ in 1..p {
        acc = matmul(&acc, &m1, n);
    }
    norm1(&acc, n).powf(1.0 / p as f64)
}

/// The principal square root of an upper triangular matrix (the recurrence of Björck and Hammarling).
fn sqrtm_triu(t: &[C], n: usize) -> Vec<C> {
    let mut r = vec![zero(); n * n];
    for j in 0..n {
        r[j * n + j] = t[j * n + j].sqrt();
        for i in (0..j).rev() {
            let mut s = t[i * n + j];
            for k in i + 1..j {
                s -= r[i * n + k] * r[k * n + j];
            }
            r[i * n + j] = s / (r[i * n + i] + r[j * n + j]);
        }
    }
    r
}

/// `X` with `(I + beta R) X = alpha R` for upper triangular `R`.
fn solve_shifted(r: &[C], n: usize, beta: f64, alpha: f64) -> Vec<C> {
    let mut x = vec![zero(); n * n];
    for col in 0..n {
        for i in (0..n).rev() {
            let mut s = r[i * n + col] * c(alpha);
            for k in i + 1..n {
                s -= (r[i * n + k] * c(beta)) * x[k * n + col];
            }
            let diag = c(1.0) + r[i * n + i] * c(beta);
            x[i * n + col] = s / diag;
        }
    }
    x
}

fn unwindk(z: C) -> i64 {
    ((z.im - std::f64::consts::PI) / (2.0 * std::f64::consts::PI)).ceil() as i64
}

fn briggs(a: C, k: usize) -> C {
    match k {
        0 => a - c(1.0),
        1 => a.sqrt() - c(1.0),
        _ => {
            let (mut a, mut k_hat) = (a, k);
            if a.arg() >= std::f64::consts::FRAC_PI_2 {
                a = a.sqrt();
                k_hat = k - 1;
            }
            let z0 = a - c(1.0);
            a = a.sqrt();
            let mut r = c(1.0) + a;
            for _ in 1..k_hat {
                a = a.sqrt();
                r *= c(1.0) + a;
            }
            z0 / r
        }
    }
}

fn cpow(base: C, p: f64) -> C {
    // base ** p for real p, as NumPy's complex power for a non-integer exponent: exp(p log base)
    if base == zero() {
        return zero();
    }
    (base.ln() * c(p)).exp()
}

fn arctanh(z: C) -> C {
    // 0.5 * log((1 + z) / (1 - z))
    ((c(1.0) + z) / (c(1.0) - z)).ln() * c(0.5)
}

fn csinh(z: C) -> C {
    (z.exp() - (-z).exp()) * c(0.5)
}

fn fractional_power_superdiag_entry(l1: C, l2: C, t12: C, p: f64) -> C {
    if l1 == l2 {
        t12 * c(p) * cpow(l1, p - 1.0)
    } else if (l2 - l1).norm() > (l1 + l2).norm() / 2.0 {
        t12 * (cpow(l2, p) - cpow(l1, p)) / (l2 - l1)
    } else {
        let z = (l2 - l1) / (l2 + l1);
        let (log_l1, log_l2) = (l1.ln(), l2.ln());
        let tmp_a = t12 * ((log_l2 + log_l1) * c(p / 2.0)).exp();
        let u = unwindk(log_l2 - log_l1);
        let at = arctanh(z);
        let tmp_b = if u != 0 {
            (at + Complex::new(0.0, std::f64::consts::PI * u as f64)) * c(p)
        } else {
            at * c(p)
        };
        let tmp_c = csinh(tmp_b) * c(2.0) / (l2 - l1);
        tmp_a * tmp_c
    }
}

fn logm_superdiag_entry(l1: C, l2: C, t12: C) -> C {
    if l1 == l2 {
        t12 / l1
    } else if (l2 - l1).norm() > (l1 + l2).norm() / 2.0 {
        t12 * (l2.ln() - l1.ln()) / (l2 - l1)
    } else {
        let z = (l2 - l1) / (l2 + l1);
        let u = unwindk(l2.ln() - l1.ln());
        if u != 0 {
            t12 * c(2.0) * (arctanh(z) + Complex::new(0.0, std::f64::consts::PI * u as f64))
                / (l2 - l1)
        } else {
            t12 * c(2.0) * arctanh(z) / (l2 - l1)
        }
    }
}

/// `(R, s, m)` of SciPy's `_inverse_squaring_helper`: `T0` is square-rooted `s` times to near the identity, `R = T - I` (with
/// the diagonal and superdiagonal replaced by their accurate values when the principal branch exists), `m` the Padé degree.
fn inverse_squaring(t0: &[C], n: usize, theta: &[f64]) -> Result<(Vec<C>, usize, usize)> {
    if (0..n).any(|i| t0[i * n + i] == zero()) {
        return Err(lin_alg("Diagonal entries of T must be nonzero"));
    }
    let mut t = t0.to_vec();
    let mut s0 = 0;
    let mut diag: Vec<C> = (0..n).map(|i| t0[i * n + i]).collect();
    while diag
        .iter()
        .map(|z| (*z - c(1.0)).norm())
        .fold(0.0, f64::max)
        > theta[7]
    {
        diag = diag.iter().map(|z| z.sqrt()).collect();
        s0 += 1;
    }
    for _ in 0..s0 {
        t = sqrtm_triu(&t, n);
    }
    let (mut s, mut k) = (s0, 0);
    let d2 = m1_power_norm(&t, n, 2);
    let mut d3 = m1_power_norm(&t, n, 3);
    let a2 = d2.max(d3);
    let mut m: Option<usize> = (1..=2).find(|&i| a2 <= theta[i]);
    while m.is_none() {
        if s > s0 {
            d3 = m1_power_norm(&t, n, 3);
        }
        let d4 = m1_power_norm(&t, n, 4);
        let a3 = d3.max(d4);
        if a3 <= theta[7] {
            let j1 = (3..=7).find(|&i| a3 <= theta[i]).unwrap_or(7);
            if j1 <= 6 {
                m = Some(j1);
                break;
            } else if a3 / 2.0 <= theta[5] && k < 2 {
                k += 1;
                t = sqrtm_triu(&t, n);
                s += 1;
                continue;
            }
        }
        let d5 = m1_power_norm(&t, n, 5);
        let a4 = d4.max(d5);
        let eta = a3.min(a4);
        if let Some(i) = (6..=7).find(|&i| eta <= theta[i]) {
            m = Some(i);
            break;
        }
        t = sqrtm_triu(&t, n);
        s += 1;
    }
    let m = m.unwrap_or(7);
    let mut r: Vec<C> = t.clone();
    for i in 0..n {
        r[i * n + i] -= c(1.0);
    }
    let principal = (0..n).all(|i| t0[i * n + i].re > 0.0 || t0[i * n + i].im != 0.0);
    if principal {
        for j in 0..n {
            r[j * n + j] = briggs(t0[j * n + j], s);
        }
        let p = 2.0_f64.powi(-(s as i32));
        for j in 0..n.saturating_sub(1) {
            r[j * n + j + 1] = fractional_power_superdiag_entry(
                t0[j * n + j],
                t0[(j + 1) * n + j + 1],
                t0[j * n + j + 1],
                p,
            );
        }
    }
    Ok((r, s, m))
}

/// Gauss-Legendre nodes and weights on `[-1, 1]`, by Newton's method on the Legendre polynomial.
fn gauss_legendre(m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; m];
    let mut weights = vec![0.0; m];
    for i in 0..m {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (m as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=m {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let (pm, pm1) = if m == 1 { (x, 1.0) } else { (p1, p0) };
            let dp = m as f64 * (x * pm - pm1) / (x * x - 1.0);
            let dx = pm / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let (mut p0, mut p1) = (1.0, x);
        for k in 2..=m {
            let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
            p0 = p1;
            p1 = p2;
        }
        let (pm, pm1) = if m == 1 { (x, 1.0) } else { (p1, p0) };
        let dp = m as f64 * (x * pm - pm1) / (x * x - 1.0);
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
    }
    // ascending nodes, as SciPy returns them
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        nodes[a]
            .partial_cmp(&nodes[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    (
        order.iter().map(|&i| nodes[i]).collect(),
        order.iter().map(|&i| weights[i]).collect(),
    )
}

fn logm_triu(t: &[C], n: usize) -> Result<Vec<C>> {
    const THETA: [f64; 17] = [
        0.0, 1.59e-5, 2.31e-3, 1.94e-2, 6.21e-2, 1.28e-1, 2.06e-1, 2.88e-1, 3.67e-1, 4.39e-1,
        5.03e-1, 5.60e-1, 6.09e-1, 6.52e-1, 6.89e-1, 7.21e-1, 7.49e-1,
    ];
    let (r, s, m) = inverse_squaring(t, n, &THETA)?;
    let (nodes, weights) = gauss_legendre(m);
    let mut u = vec![zero(); n * n];
    for (w, x) in weights.iter().zip(&nodes) {
        let (alpha, beta) = (0.5 * w, 0.5 + 0.5 * x);
        let term = solve_shifted(&r, n, beta, alpha);
        for (a, b) in u.iter_mut().zip(term) {
            *a += b;
        }
    }
    let scale = c(2.0_f64.powi(s as i32));
    for v in &mut u {
        *v *= scale;
    }
    let principal = (0..n).all(|i| t[i * n + i].re > 0.0 || t[i * n + i].im != 0.0);
    if principal {
        for i in 0..n {
            u[i * n + i] = t[i * n + i].ln();
        }
        for i in 0..n.saturating_sub(1) {
            u[i * n + i + 1] =
                logm_superdiag_entry(t[i * n + i], t[(i + 1) * n + i + 1], t[i * n + i + 1]);
        }
    }
    Ok(u)
}

fn is_upper(a: &[f64], n: usize) -> bool {
    (0..n).all(|i| (0..i).all(|j| a[i * n + j] == 0.0))
}

/// `scipy.linalg.logm(A)`: the principal matrix logarithm of a real matrix; real when the result's imaginary part is zero within
/// SciPy's tolerance. A matrix with no logarithm gives NaNs, as in SciPy.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn logm(a: &NdArray<f64>) -> Result<MatrixValue> {
    let n = square(a).map_err(|_| value_error("expected a square matrix"))?;
    finite(a)?;
    if n == 0 {
        return Ok(MatrixValue::Real(a.copy()));
    }
    let ad = a.to_vec();
    let tiny = 1e-20;
    let force = |t: &mut Vec<C>| {
        for i in 0..n {
            if t[i * n + i] == zero() {
                t[i * n + i] = c(tiny);
            }
        }
    };
    let result = if is_upper(&ad, n) {
        let mut t: Vec<C> = ad.iter().map(|&x| c(x)).collect();
        force(&mut t);
        logm_triu(&t, n)
    } else {
        let (mut t, z, n2) = complex_schur(a)?;
        force(&mut t);
        logm_triu(&t, n2).map(|u| conjugate_by(&z, &u, n2))
    };
    match result {
        Ok(u) => maybe_real(u, n),
        Err(_) => Ok(MatrixValue::Real(NdArray::from_vec(
            vec![f64::NAN; n * n],
            &[n, n],
        )?)),
    }
}

fn matrix_power(a: &[f64], n: usize, p: i64) -> Result<Vec<f64>> {
    let mul = |x: &[f64], y: &[f64]| {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                for j in 0..n {
                    out[i * n + j] += x[i * n + k] * y[k * n + j];
                }
            }
        }
        out
    };
    let mut base = if p < 0 {
        super::basic::inv(&NdArray::from_vec(a.to_vec(), &[n, n])?)?.to_vec()
    } else {
        a.to_vec()
    };
    let mut e = p.unsigned_abs();
    let mut acc: Vec<f64> = (0..n * n)
        .map(|q| if q / n == q % n { 1.0 } else { 0.0 })
        .collect();
    while e > 0 {
        if e & 1 == 1 {
            acc = mul(&acc, &base);
        }
        base = mul(&base, &base);
        e >>= 1;
    }
    Ok(acc)
}

fn solve_upper(n: usize, ident_plus: &[C], rhs: &[C]) -> Vec<C> {
    // X with ident_plus X = rhs, ident_plus upper triangular
    let mut x = vec![zero(); n * n];
    for col in 0..n {
        for i in (0..n).rev() {
            let mut s = rhs[i * n + col];
            for k in i + 1..n {
                s -= ident_plus[i * n + k] * x[k * n + col];
            }
            x[i * n + col] = s / ident_plus[i * n + i];
        }
    }
    x
}

fn pade_constant(i: usize, t: f64) -> f64 {
    if i == 1 {
        -t
    } else if i.is_multiple_of(2) {
        let j = (i / 2) as f64;
        (-j + t) / (2.0 * (2.0 * j - 1.0))
    } else {
        let j = ((i - 1) / 2) as f64;
        (-j - t) / (2.0 * (2.0 * j + 1.0))
    }
}

fn fractional_power_pade(r: &[C], t: f64, m: usize, n: usize) -> Vec<C> {
    let ident = identity(n);
    let scaled = |k: f64| -> Vec<C> { r.iter().map(|&x| x * c(k)).collect() };
    let mut y = scaled(pade_constant(2 * m, t));
    for j in (1..2 * m).rev() {
        let rhs = scaled(pade_constant(j, t));
        let sum: Vec<C> = ident.iter().zip(&y).map(|(&a, &b)| a + b).collect();
        y = solve_upper(n, &sum, &rhs);
    }
    ident.iter().zip(&y).map(|(&a, &b)| a + b).collect()
}

fn remainder_matrix_power_triu(t0: &[C], t: f64, n: usize) -> Result<Vec<C>> {
    const THETA: [f64; 8] = [
        0.0, 1.51e-5, 2.24e-3, 1.88e-2, 6.04e-2, 1.24e-1, 2.00e-1, 2.79e-1,
    ];
    let diag_only = (0..n).all(|i| (0..n).all(|j| i == j || t0[i * n + j] == zero()));
    if diag_only {
        let mut u = vec![zero(); n * n];
        for i in 0..n {
            u[i * n + i] = cpow(t0[i * n + i], t);
        }
        return Ok(u);
    }
    let (r, s, m) = inverse_squaring(t0, n, &THETA)?;
    let neg_r: Vec<C> = r.iter().map(|&x| -x).collect();
    let mut u = fractional_power_pade(&neg_r, t, m, n);
    let principal = (0..n).all(|i| t0[i * n + i].re > 0.0 || t0[i * n + i].im != 0.0);
    for i in (0..=s).rev() {
        if i < s {
            u = matmul(&u, &u, n);
        } else if principal {
            let p = t * 2.0_f64.powi(-(i as i32));
            for j in 0..n {
                u[j * n + j] = cpow(t0[j * n + j], p);
            }
            for j in 0..n.saturating_sub(1) {
                u[j * n + j + 1] = fractional_power_superdiag_entry(
                    t0[j * n + j],
                    t0[(j + 1) * n + j + 1],
                    t0[j * n + j + 1],
                    p,
                );
            }
        }
    }
    Ok(u)
}

/// `scipy.linalg.fractional_matrix_power(A, t)`: `A` to the power `t`, by the Schur form and inverse scaling and squaring. The
/// result is complex when the Schur form is, or an eigenvalue is negative.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs; `LinAlgError` for a singular matrix and a negative
/// non-integer power.
pub fn fractional_matrix_power(a: &NdArray<f64>, p: f64) -> Result<MatrixValue> {
    let n = square(a).map_err(|_| value_error("expected a square matrix"))?;
    finite(a)?;
    let ad = a.to_vec();
    if p == p.trunc() {
        return Ok(MatrixValue::Real(NdArray::from_vec(
            matrix_power(&ad, n, p as i64)?,
            &[n, n],
        )?));
    }
    let sv = svdvals(a)?.to_vec();
    let smallest = sv.last().copied().unwrap_or(0.0);
    if smallest != 0.0 {
        let k2 = sv[0] / smallest;
        let (p1, p2) = (p - p.floor(), p - p.ceil());
        let (whole, b) = if p1 * k2.powf(1.0 - p1) <= -p2 * k2 {
            (p.floor() as i64, p1)
        } else {
            (p.ceil() as i64, p2)
        };
        // the remainder power of A by its Schur form
        let (t, z, n2, complex) = if is_upper(&ad, n) {
            (ad.iter().map(|&x| c(x)).collect::<Vec<_>>(), None, n, false)
        } else {
            let (t, z, n2) = complex_schur(a)?;
            let (tr, _) = super::matfuncs::schur(a)?;
            let real_schur = is_upper(&tr.to_vec(), n);
            (t, Some(z), n2, !real_schur)
        };
        if (0..n2).all(|i| t[i * n2 + i] != zero()) {
            let negative = (0..n2).any(|i| t[i * n2 + i].im == 0.0 && t[i * n2 + i].re < 0.0);
            let u = remainder_matrix_power_triu(&t, b, n2)?;
            let rem = match &z {
                Some(z) => conjugate_by(z, &u, n2),
                None => u,
            };
            let q = matrix_power(&ad, n, whole)?;
            let qc: Vec<C> = q.iter().map(|&x| c(x)).collect();
            let out = matmul(&qc, &rem, n);
            return if complex || negative {
                Ok(MatrixValue::Complex(NdArray::from_vec(out, &[n, n])?))
            } else {
                Ok(MatrixValue::Real(NdArray::from_vec(
                    out.iter().map(|z| z.re).collect(),
                    &[n, n],
                )?))
            };
        }
    }
    if p < 0.0 {
        return Ok(MatrixValue::Real(NdArray::from_vec(
            vec![f64::NAN; n * n],
            &[n, n],
        )?));
    }
    let (p1, whole) = (p - p.floor(), p.floor() as i64);
    let (r, _) = super::matfuncs2::funm(a, |x| cpow(x, p1))?;
    let q = matrix_power(&ad, n, whole)?;
    match r {
        MatrixValue::Real(r) => {
            let rd = r.to_vec();
            let mut out = vec![0.0; n * n];
            for i in 0..n {
                for k in 0..n {
                    for j in 0..n {
                        out[i * n + j] += q[i * n + k] * rd[k * n + j];
                    }
                }
            }
            Ok(MatrixValue::Real(NdArray::from_vec(out, &[n, n])?))
        }
        MatrixValue::Complex(r) => {
            let qc: Vec<C> = q.iter().map(|&x| c(x)).collect();
            Ok(MatrixValue::Complex(NdArray::from_vec(
                matmul(&qc, &r.to_vec(), n),
                &[n, n],
            )?))
        }
    }
}
