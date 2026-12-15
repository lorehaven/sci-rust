//! More of `scipy.special`: the orthogonal polynomials as coefficient lists (`chebyt`, `legendre`, `hermite`, ...), zeros of the
//! Airy and Kelvin functions, integrals of Bessel and Struve functions (`iti0k0`, `itj0y0`, ...), Riccati-Bessel functions,
//! `lmbda`, `h1vp`/`h2vp`, `besselpoly`, `diric`, `nbdtri`, `digammainv`, `bernoulli`, `euler`, `stirling2` and the softmax family.

#![allow(clippy::needless_range_loop, clippy::cast_precision_loss)]

use crate::widest::widened;
use std::f64::consts::PI;

use super::{
    airy, bei, beip, ber, berp, betaincinv, binom, gammaln, hankel1, hankel2, i0, j0, jv, k0, kei,
    keip, ker, kerp, modstruve, psi, spherical_jn, spherical_yn, struve, y0,
};
use num_rs::ndarray::NdArray;

use crate::integrate::quad_with;
use crate::optimize::brentq;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

// ---------------------------------------------------------------------------------------------------------------------
// orthogonal polynomials, as `numpy.poly1d(...).coeffs` (highest power first)

type Poly = Vec<f64>; // lowest power first while building

fn pmul_x(p: &Poly) -> Poly {
    let mut out = vec![0.0];
    out.extend_from_slice(p);
    out
}

fn pcomb(a: &Poly, ca: f64, b: &Poly, cb: f64) -> Poly {
    let n = a.len().max(b.len());
    (0..n)
        .map(|i| ca * a.get(i).copied().unwrap_or(0.0) + cb * b.get(i).copied().unwrap_or(0.0))
        .collect()
}

fn finish(mut p: Poly) -> Vec<f64> {
    while p.len() > 1 && p.last() == Some(&0.0) {
        p.pop();
    }
    p.reverse();
    p
}

fn check_n(n: i64) -> Result<usize> {
    usize::try_from(n).map_err(|_| value_error("n must be nonnegative."))
}

/// Builds `P_n` from `P_0 = [1]`, `P_1` and the three-term recurrence `P_{k+1} = (a_k x + b_k) P_k - c_k P_{k-1}`.
fn recur_poly(n: usize, p1: Poly, step: impl Fn(usize) -> (f64, f64, f64)) -> Vec<f64> {
    if n == 0 {
        return vec![1.0];
    }
    let (mut prev, mut cur) = (vec![1.0], p1);
    for k in 1..n {
        let (a, b, c) = step(k);
        let next = pcomb(&pcomb(&pmul_x(&cur), a, &cur, b), 1.0, &prev, -c);
        prev = cur;
        cur = next;
    }
    finish(cur)
}

/// `scipy.special.chebyt(n)`: the coefficients of the Chebyshev polynomial of the first kind (highest power first).
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn chebyt(n: i64) -> Result<Vec<f64>> {
    Ok(recur_poly(check_n(n)?, vec![0.0, 1.0], |_| (2.0, 0.0, 1.0)))
}

/// `scipy.special.chebyu(n)`: the Chebyshev polynomial of the second kind.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn chebyu(n: i64) -> Result<Vec<f64>> {
    Ok(recur_poly(check_n(n)?, vec![0.0, 2.0], |_| (2.0, 0.0, 1.0)))
}

fn scale_arg(p: &[f64], s: f64) -> Vec<f64> {
    // coefficients highest first; p(s x)
    let deg = p.len() - 1;
    p.iter()
        .enumerate()
        .map(|(i, c)| c * s.powi((deg - i) as i32))
        .collect()
}

/// `scipy.special.chebyc(n)`: `C_n(x) = 2 T_n(x / 2)`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn chebyc(n: i64) -> Result<Vec<f64>> {
    let t = chebyt(n)?;
    Ok(if n == 0 {
        vec![2.0]
    } else {
        scale_arg(&t, 0.5).iter().map(|c| 2.0 * c).collect()
    })
}

/// `scipy.special.chebys(n)`: `S_n(x) = U_n(x / 2)`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn chebys(n: i64) -> Result<Vec<f64>> {
    Ok(scale_arg(&chebyu(n)?, 0.5))
}

/// `scipy.special.legendre(n)`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn legendre(n: i64) -> Result<Vec<f64>> {
    Ok(recur_poly(check_n(n)?, vec![0.0, 1.0], |k| {
        (
            (2 * k + 1) as f64 / (k + 1) as f64,
            0.0,
            k as f64 / (k + 1) as f64,
        )
    }))
}

/// `scipy.special.hermite(n)`: the physicists' Hermite polynomial.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn hermite(n: i64) -> Result<Vec<f64>> {
    Ok(recur_poly(check_n(n)?, vec![0.0, 2.0], |k| {
        (2.0, 0.0, 2.0 * k as f64)
    }))
}

/// `scipy.special.hermitenorm(n)`: the probabilists' Hermite polynomial.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn hermitenorm(n: i64) -> Result<Vec<f64>> {
    Ok(recur_poly(check_n(n)?, vec![0.0, 1.0], |k| {
        (1.0, 0.0, k as f64)
    }))
}

/// `scipy.special.genlaguerre(n, alpha)`.
///
/// # Errors
/// `ValueError` for a negative `n` or `alpha <= -1`.
pub fn genlaguerre(n: i64, alpha: f64) -> Result<Vec<f64>> {
    if alpha <= -1.0 {
        return Err(value_error("alpha must be > -1"));
    }
    Ok(recur_poly(check_n(n)?, vec![1.0 + alpha, -1.0], |k| {
        let kf = k as f64;
        (
            -1.0 / (kf + 1.0),
            (2.0 * kf + 1.0 + alpha) / (kf + 1.0),
            (kf + alpha) / (kf + 1.0),
        )
    }))
}

/// `scipy.special.laguerre(n)`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn laguerre(n: i64) -> Result<Vec<f64>> {
    genlaguerre(n, 0.0)
}

/// `scipy.special.gegenbauer(n, alpha)`.
///
/// # Errors
/// `ValueError` for a negative `n` or `alpha <= -1/2`.
pub fn gegenbauer(n: i64, alpha: f64) -> Result<Vec<f64>> {
    if alpha <= -0.5 {
        return Err(value_error("alpha must be greater than -0.5"));
    }
    Ok(recur_poly(check_n(n)?, vec![0.0, 2.0 * alpha], |k| {
        let kf = k as f64;
        (
            2.0 * (kf + alpha) / (kf + 1.0),
            0.0,
            (kf + 2.0 * alpha - 1.0) / (kf + 1.0),
        )
    }))
}

/// `scipy.special.jacobi(n, alpha, beta)`.
///
/// # Errors
/// `ValueError` for a negative `n`, or `alpha` or `beta` at most `-1`.
pub fn jacobi(n: i64, alpha: f64, beta: f64) -> Result<Vec<f64>> {
    if alpha <= -1.0 || beta <= -1.0 {
        return Err(value_error("alpha and beta must be greater than -1."));
    }
    let (a, b) = (alpha, beta);
    Ok(recur_poly(
        check_n(n)?,
        vec![0.5 * (a - b), 0.5 * (a + b + 2.0)],
        |k| {
            let kf = k as f64;
            let s = 2.0 * kf + a + b;
            let den = 2.0 * (kf + 1.0) * (kf + a + b + 1.0) * s;
            (
                (s + 1.0) * (s + 2.0) * s / den,
                (s + 1.0) * (a * a - b * b) / den,
                2.0 * (kf + a) * (kf + b) * (s + 2.0) / den,
            )
        },
    ))
}

/// The polynomial `p(2 x - 1)` for coefficients highest first.
fn shift(p: &[f64]) -> Vec<f64> {
    let mut acc = vec![0.0];
    for c in p {
        // acc = acc * (2x - 1) + c  (lowest first)
        let mut next = vec![0.0; acc.len() + 1];
        for (i, a) in acc.iter().enumerate() {
            next[i + 1] += 2.0 * a;
            next[i] -= a;
        }
        next[0] += c;
        acc = next;
    }
    finish(acc)
}

/// `scipy.special.sh_legendre(n)`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn sh_legendre(n: i64) -> Result<Vec<f64>> {
    Ok(shift(&legendre(n)?))
}

/// `scipy.special.sh_chebyt(n)`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn sh_chebyt(n: i64) -> Result<Vec<f64>> {
    Ok(shift(&chebyt(n)?))
}

/// `scipy.special.sh_chebyu(n)`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn sh_chebyu(n: i64) -> Result<Vec<f64>> {
    Ok(shift(&chebyu(n)?))
}

/// `scipy.special.sh_jacobi(n, p, q)`.
///
/// # Errors
/// `ValueError` for a negative `n` or `p - q <= -1` or `q <= 0`.
pub fn sh_jacobi(n: i64, p: f64, q: f64) -> Result<Vec<f64>> {
    if p - q <= -1.0 || q <= 0.0 {
        return Err(value_error(
            "(p - q) must be greater than -1, and q must be greater than 0.",
        ));
    }
    let norm = binom(2.0 * n as f64 + p - 1.0, n as f64);
    Ok(shift(&jacobi(n, p - q, q - 1.0)?)
        .iter()
        .map(|c| c / norm)
        .collect())
}

// ---------------------------------------------------------------------------------------------------------------------
// zeros

/// The first `nt` zeros above `start` of `f`, found by scanning with the given step and refining by Brent's method.
fn scan_zeros(f: impl Fn(f64) -> f64, start: f64, step: f64, nt: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(nt);
    let (mut a, mut fa) = (start, f(start));
    while out.len() < nt {
        let b = a + step;
        let fb = f(b);
        if fa == 0.0 {
            out.push(a);
        } else if fa * fb < 0.0
            && let Ok(r) = brentq(&f, a, b, 1e-15, 4.0 * f64::EPSILON, 200)
        {
            out.push(r.root);
        }
        a = b;
        fa = fb;
    }
    out
}

/// `scipy.special.ai_zeros(nt)`: the first `nt` zeros `a` of `Ai`, of `Ai'` (`ap`), and `Ai(ap)`, `Ai'(a)`.
#[must_use]
pub fn ai_zeros(nt: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let neg = |g: fn(f64) -> f64| move |x: f64| g(-x);
    let a: Vec<f64> = scan_zeros(neg(|x| airy(x).0), 0.5, 0.05, nt)
        .iter()
        .map(|v| -v)
        .collect();
    let ap: Vec<f64> = scan_zeros(neg(|x| airy(x).1), 0.5, 0.05, nt)
        .iter()
        .map(|v| -v)
        .collect();
    let ai = ap.iter().map(|x| airy(*x).0).collect();
    let aip = a.iter().map(|x| airy(*x).1).collect();
    (a, ap, ai, aip)
}

/// `scipy.special.bi_zeros(nt)`: the first `nt` zeros of `Bi`, of `Bi'`, and `Bi(b')`, `Bi'(b)`.
#[must_use]
pub fn bi_zeros(nt: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let b: Vec<f64> = scan_zeros(|x| airy(-x).2, 0.5, 0.05, nt)
        .iter()
        .map(|v| -v)
        .collect();
    let bp: Vec<f64> = scan_zeros(|x| airy(-x).3, 0.1, 0.05, nt)
        .iter()
        .map(|v| -v)
        .collect();
    let bi = bp.iter().map(|x| airy(*x).2).collect();
    let bip = b.iter().map(|x| airy(*x).3).collect();
    (b, bp, bi, bip)
}

macro_rules! kelvin_zeros {
    ($(#[$m:meta])* $name:ident, $f:ident, $start:expr) => {
        $(#[$m])*
        #[must_use]
        pub fn $name(nt: usize) -> Vec<f64> {
            scan_zeros($f, $start, 0.02, nt)
        }
    };
}

kelvin_zeros!(
    /// `scipy.special.ber_zeros(nt)`.
    ber_zeros,
    ber,
    0.1
);
kelvin_zeros!(
    /// `scipy.special.bei_zeros(nt)`.
    bei_zeros,
    bei,
    0.1
);
kelvin_zeros!(
    /// `scipy.special.ker_zeros(nt)`.
    ker_zeros,
    ker,
    0.1
);
kelvin_zeros!(
    /// `scipy.special.kei_zeros(nt)`.
    kei_zeros,
    kei,
    0.1
);
kelvin_zeros!(
    /// `scipy.special.berp_zeros(nt)`.
    berp_zeros,
    berp,
    0.1
);
kelvin_zeros!(
    /// `scipy.special.beip_zeros(nt)`.
    beip_zeros,
    beip,
    0.1
);
kelvin_zeros!(
    /// `scipy.special.kerp_zeros(nt)`.
    kerp_zeros,
    kerp,
    0.1
);
kelvin_zeros!(
    /// `scipy.special.keip_zeros(nt)`.
    keip_zeros,
    keip,
    0.1
);

// ---------------------------------------------------------------------------------------------------------------------
// integrals of Bessel and Struve functions

fn integral(f: impl FnMut(f64) -> f64, a: f64, b: f64) -> f64 {
    quad_with(f, a, b, 1e-13, 1e-13, 400).value
}

/// The integral of an oscillating, decaying function from `a` to infinity: partial sums over segments of length `pi`, accelerated by
/// repeated averaging (the Euler transform of the alternating series of segment integrals).
fn oscillating_tail(mut f: impl FnMut(f64) -> f64, a: f64) -> f64 {
    let mut sums = Vec::with_capacity(60);
    let mut acc = 0.0;
    for k in 0..60 {
        let lo = a + f64::from(k) * PI;
        acc += quad_with(&mut f, lo, lo + PI, 1e-15, 1e-14, 100).value;
        sums.push(acc);
    }
    let mut v = sums[30..].to_vec();
    while v.len() > 1 {
        v = v.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    }
    v[0]
}

/// `scipy.special.iti0k0(x)`: the integrals of `I0` and `K0` from 0 to `x`.
#[must_use]
pub fn iti0k0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (-integral(i0, 0.0, -x), f64::NAN);
    }
    (integral(i0, 0.0, x), integral(k0, 0.0, x))
}

/// `scipy.special.it2i0k0(x)`: the integral of `(I0(t) - 1) / t` from 0 to `x` and of `K0(t) / t` from `x` to infinity.
#[must_use]
pub fn it2i0k0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (f64::NAN, f64::NAN);
    }
    (
        integral(|t| if t == 0.0 { 0.0 } else { (i0(t) - 1.0) / t }, 0.0, x),
        integral(|t| k0(t) / t, x, f64::INFINITY),
    )
}

/// `scipy.special.itj0y0(x)`: the integrals of `J0` and `Y0` from 0 to `x`.
#[must_use]
pub fn itj0y0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (-integral(j0, 0.0, -x), f64::NAN);
    }
    (integral(j0, 0.0, x), integral(y0, 0.0, x))
}

/// `scipy.special.it2j0y0(x)`: the integral of `(1 - J0(t)) / t` from 0 to `x` and of `Y0(t) / t` from `x` to infinity.
#[must_use]
pub fn it2j0y0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (f64::NAN, f64::NAN);
    }
    (
        integral(|t| if t == 0.0 { 0.0 } else { (1.0 - j0(t)) / t }, 0.0, x),
        oscillating_tail(|t| y0(t) / t, x),
    )
}

/// `scipy.special.itstruve0(x)`: the integral of the Struve function `H0` from 0 to `x`.
#[must_use]
pub fn itstruve0(x: f64) -> f64 {
    if x < 0.0 {
        f64::NAN
    } else {
        integral(|t| struve(0.0, t), 0.0, x)
    }
}

/// `scipy.special.itmodstruve0(x)`: the integral of the modified Struve function `L0` from 0 to `x`.
#[must_use]
pub fn itmodstruve0(x: f64) -> f64 {
    if x < 0.0 {
        f64::NAN
    } else {
        integral(|t| modstruve(0.0, t), 0.0, x)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Riccati-Bessel, Lambda, Hankel derivatives, besselpoly

fn sph_derivative(f: impl Fn(i32, f64) -> f64, k: i32, x: f64) -> f64 {
    if k == 0 {
        -f(1, x)
    } else {
        f(k - 1, x) - f64::from(k + 1) / x * f(k, x)
    }
}

/// `scipy.special.riccati_jn(n, x)`: `x j_k(x)` and its derivative for `k = 0..=n`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn riccati_jn(n: i64, x: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = check_n(n)?;
    let v: Vec<f64> = (0..=n).map(|k| x * spherical_jn(k as i32, x)).collect();
    let d = (0..=n)
        .map(|k| x * sph_derivative(spherical_jn, k as i32, x) + spherical_jn(k as i32, x))
        .collect();
    Ok((v, d))
}

/// `scipy.special.riccati_yn(n, x)`: `x y_k(x)` and its derivative for `k = 0..=n`.
///
/// # Errors
/// `ValueError` for a negative `n`.
pub fn riccati_yn(n: i64, x: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = check_n(n)?;
    let v: Vec<f64> = (0..=n).map(|k| x * spherical_yn(k as i32, x)).collect();
    let d = (0..=n)
        .map(|k| x * sph_derivative(spherical_yn, k as i32, x) + spherical_yn(k as i32, x))
        .collect();
    Ok((v, d))
}

/// `scipy.special.lmbda(v, x)`: the Lambda functions `Λ_u(x) = Γ(u + 1) (2 / x)^u J_u(x)` and their derivatives for
/// `u = v0, v0 + 1, ..., v` where `v0 = v - floor(v)`.
///
/// # Errors
/// `ValueError` for a negative `v` or `x`.
pub fn lmbda(v: f64, x: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    if v < 0.0 || x < 0.0 {
        return Err(value_error("argument must be > 0."));
    }
    let v0 = v - v.floor();
    let count = v.floor() as usize + 1;
    let lam = |u: f64| -> f64 {
        if x == 0.0 {
            if u == 0.0 { 1.0 } else { 0.0 }
        } else {
            (gammaln(u + 1.0) + u * (2.0 / x).ln()).exp() * jv(u, x)
        }
    };
    let vl: Vec<f64> = (0..count).map(|k| lam(v0 + k as f64)).collect();
    let dl = (0..count)
        .map(|k| -x / (2.0 * (v0 + k as f64 + 1.0)) * lam(v0 + k as f64 + 1.0))
        .collect();
    Ok((vl, dl))
}

fn hankel_vp(h: fn(f64, f64) -> (f64, f64), v: f64, z: f64, n: u32) -> (f64, f64) {
    if n == 0 {
        return h(v, z);
    }
    let (mut re, mut im) = (0.0, 0.0);
    for k in 0..=n {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let (a, b) = h(v - f64::from(n) + 2.0 * f64::from(k), z);
        let c = sign * binom(f64::from(n), f64::from(k)) / 2f64.powi(n as i32);
        re += c * a;
        im += c * b;
    }
    (re, im)
}

/// `scipy.special.h1vp(v, z, n)`: the `n`-th derivative of the Hankel function of the first kind (real and imaginary parts).
#[must_use]
pub fn h1vp(v: f64, z: f64, n: u32) -> (f64, f64) {
    hankel_vp(hankel1, v, z, n)
}

/// `scipy.special.h2vp(v, z, n)`: the `n`-th derivative of the Hankel function of the second kind.
#[must_use]
pub fn h2vp(v: f64, z: f64, n: u32) -> (f64, f64) {
    hankel_vp(hankel2, v, z, n)
}

/// `scipy.special.besselpoly(a, lam, nu)`: the integral of `x^lam J_nu(2 a x)` from 0 to 1.
#[must_use]
pub fn besselpoly(a: f64, lam: f64, nu: f64) -> f64 {
    if a == 0.0 {
        return if nu == 0.0 { 1.0 / (lam + 1.0) } else { 0.0 };
    }
    let mut sum = 0.0;
    let mut term_head = (nu * a.abs().ln() + 0.0).exp() * a.signum().powf(nu);
    for k in 0..200 {
        let kf = f64::from(k);
        let t = (2.0 * kf * a.abs().ln() - gammaln(kf + 1.0) - gammaln(kf + nu + 1.0)).exp()
            / (2.0 * kf + nu + lam + 1.0);
        let t = if k % 2 == 0 { t } else { -t };
        sum += t;
        if t.abs() < 1e-17 * sum.abs() && k > 3 {
            break;
        }
    }
    if a < 0.0 {
        term_head = a.abs().powf(nu);
    }
    sum * term_head
}

// ---------------------------------------------------------------------------------------------------------------------
// small functions

/// `scipy.special.diric(x, n)`: the periodic sinc (Dirichlet) function `sin(n x / 2) / (n sin(x / 2))`.
#[must_use]
pub fn diric(x: f64, n: f64) -> f64 {
    if n <= 0.0 || n != n.floor() {
        return f64::NAN;
    }
    let z = x / (2.0 * PI);
    if (z - z.round()).abs() < f64::EPSILON {
        return (-1f64).powf(z.round() * (n - 1.0));
    }
    (n * x / 2.0).sin() / (n * (x / 2.0).sin())
}

/// `scipy.special.nbdtri(k, n, p)`: the inverse of `nbdtr` in the probability.
#[must_use]
pub fn nbdtri(k: u32, n: u32, p: f64) -> f64 {
    betaincinv(f64::from(n), f64::from(k) + 1.0, p)
}

/// `scipy.special.digamma(x)`: the digamma function (`psi`).
#[must_use]
pub fn digamma(x: f64) -> f64 {
    psi(x)
}

/// `scipy.special.bernoulli(n)`: `B_0, ..., B_n` (with `B_1 = -1/2`).
#[must_use]
pub fn bernoulli(n: usize) -> Vec<f64> {
    let mut b = vec![0.0; n.max(1) + 1];
    b[0] = 1.0;
    for m in 1..=n {
        let s: f64 = (0..m).map(|k| binom((m + 1) as f64, k as f64) * b[k]).sum();
        b[m] = -s / (m + 1) as f64;
    }
    b.truncate(n + 1);
    b
}

/// `scipy.special.euler(n)`: the Euler numbers `E_0, ..., E_n`.
#[must_use]
pub fn euler(n: usize) -> Vec<f64> {
    let mut e = vec![0.0; n.max(1) + 1];
    e[0] = 1.0;
    for m in 1..=n / 2 {
        let s: f64 = (0..m)
            .map(|k| binom((2 * m) as f64, (2 * k) as f64) * e[2 * k])
            .sum();
        e[2 * m] = -s;
    }
    e.truncate(n + 1);
    e
}

/// `scipy.special.stirling2(n, k)`: the number of ways to partition `n` elements into `k` non-empty sets.
#[must_use]
pub fn stirling2(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    if n == 0 {
        return 1.0;
    }
    if k == 0 {
        return 0.0;
    }
    let mut row = vec![0.0; k + 1];
    row[0] = 1.0;
    for i in 1..=n {
        for j in (1..=k.min(i)).rev() {
            row[j] = j as f64 * row[j] + row[j - 1];
        }
        row[0] = 0.0;
    }
    row[k]
}

/// `scipy.special.softplus(x)`: `log(1 + exp(x))`.
#[must_use]
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `scipy.special.sinc(x)`: `sin(pi x) / (pi x)`.
#[must_use]
pub fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// `scipy.special.expm1(x)`.
#[must_use]
pub fn expm1(x: f64) -> f64 {
    x.exp_m1()
}

/// `scipy.special.log1p(x)`.
#[must_use]
pub fn log1p(x: f64) -> f64 {
    x.ln_1p()
}

/// `numpy.sum` of a contiguous array: pairwise summation over blocks of eight accumulators.
pub(crate) fn pairwise_sum(a: &[f64]) -> f64 {
    #[inline(always)]
    fn leaf(a: &[f64]) -> f64 {
        let (eights, rest) = a.as_chunks::<8>();
        let Some((first, others)) = eights.split_first() else {
            return rest.iter().fold(0.0, |s, v| s + v);
        };
        let mut r = *first;
        for c in others {
            for (s, v) in r.iter_mut().zip(c) {
                *s += v;
            }
        }
        let mut res = (r[0] + r[1]) + (r[2] + r[3]) + ((r[4] + r[5]) + (r[6] + r[7]));
        for v in rest {
            res += v;
        }
        res
    }
    fn split(a: &[f64]) -> f64 {
        // not through `wide`: the eight accumulators would share one 512-bit register, one chain of additions instead of two
        if a.len() <= 128 {
            return leaf(a);
        }
        let half = a.len() / 2;
        let (left, right) = a.split_at(half - half % 8);
        split(left) + split(right)
    }
    split(a)
}

widened! {
    /// The largest value, NaNs left out (`-inf` when there is none): 32 running maxima, so that the loop is not one long
    /// chain of dependent operations. Only the sign of a zero result can depend on the order, which the callers do not see.
    fn max_value(x: &[f64]) -> f64 {
        let (blocks, rest) = x.as_chunks::<32>();
        let mut m = [f64::NEG_INFINITY; 32];
        for c in blocks {
            for (m, &v) in m.iter_mut().zip(c) {
                *m = if v > *m { v } else { *m };
            }
        }
        m.iter()
            .chain(rest)
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b))
    }
}

/// `scipy.special.logsumexp(a)`: `log(sum(exp(a)))` without overflow.
#[must_use]
pub fn logsumexp(a: &[f64]) -> f64 {
    let m = max_value(a);
    if !m.is_finite() {
        return if a.iter().any(|v| v.is_nan()) {
            f64::NAN
        } else {
            m
        };
    }
    m + exp_shifted_sum(a, m).ln()
}

/// `scipy.special.softmax(x)`.
#[must_use]
pub fn softmax(x: &[f64]) -> Vec<f64> {
    let m = max_value(x);
    let mut out = if x.len() <= CACHE_FIT {
        exp_shifted(x, m)
    } else {
        // a long array in blocks that stay in the cache
        let mut out = Vec::with_capacity(x.len());
        for xs in x.chunks(BLOCK) {
            out.append(&mut exp_shifted(xs, m));
        }
        out
    };
    let s = pairwise_sum(&out);
    scale_down(&mut out, s);
    out
}

/// Arrays up to this many values are handled whole; longer ones in blocks of [`BLOCK`].
const CACHE_FIT: usize = 1 << 18;
const BLOCK: usize = 4096;

widened! {
    /// `v /= s` for every element.
    fn scale_down(v: &mut [f64], s: f64) {
        for e in v {
            *e /= s;
        }
    }
}

widened! {
    /// `v - c` for every element.
    fn minus(x: &[f64], c: f64) -> Vec<f64> {
        x.iter().map(|v| v - c).collect()
    }
}

/// `exp(x_i - m)` for every element, through the vectorised `exp` of `num-rs` (the C library's `exp` is several times slower
/// on a long array).
fn exp_shifted(x: &[f64], m: f64) -> Vec<f64> {
    num_rs::exp(&NdArray::from_values(minus(x, m)))
        .into_data()
        .into_parts()
        .0
}

/// [`pairwise_sum`] of `exp(x_i - m)`: the same halving of a long array, the exponentials taken a block at a time.
fn exp_shifted_sum(x: &[f64], m: f64) -> f64 {
    if x.len() <= BLOCK {
        return pairwise_sum(&exp_shifted(x, m));
    }
    let half = x.len() / 2;
    let (left, right) = x.split_at(half - half % 8);
    exp_shifted_sum(left, m) + exp_shifted_sum(right, m)
}

/// `scipy.special.log_softmax(x)`.
#[must_use]
pub fn log_softmax(x: &[f64]) -> Vec<f64> {
    let l = logsumexp(x);
    minus(x, l)
}

#[cfg(test)]
mod softmax_block_tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one_across_blocks() {
        for n in [0_usize, 1, 2, 4095, 4096, 4097, 10_000, 262_145, 300_000] {
            let x: Vec<f64> = (0..n).map(|i| ((i * 31 % 17) as f64) * 0.3 - 2.0).collect();
            let s = softmax(&x);
            assert_eq!(s.len(), n);
            if n > 0 {
                assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let denom: f64 = x.iter().map(|v| (v - m).exp()).sum();
                for (v, sv) in x.iter().zip(&s) {
                    assert!((sv - (v - m).exp() / denom).abs() <= 1e-14);
                }
            }
        }
        assert!(softmax(&[1.0, f64::NAN]).iter().all(|v| v.is_nan()));
        let big = softmax(&[1000.0, 1000.0]);
        assert!((big[0] - 0.5).abs() < 1e-15);
        let inf = softmax(&[f64::NEG_INFINITY, 0.0]);
        assert_eq!(inf, vec![0.0, 1.0]);
    }
}
