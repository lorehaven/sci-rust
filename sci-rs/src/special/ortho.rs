//! Orthogonal polynomials: the `eval_*` functions (integer degree, by the three-term recurrences) and the `roots_*` functions
//! (the nodes and weights of the Gaussian quadratures, by the Golub-Welsch eigenproblem, polished by Newton's method).

use crate::widest::widened;
use std::f64::consts::PI;

use num_rs::ndarray::NdArray;

use super::gamma::{gamma, gammaln};
use crate::Result;

/// The degree as an integer if `n` is a non-negative whole number.
fn degree(n: f64) -> Option<u32> {
    (n >= 0.0 && n == n.floor() && n < 1e9).then_some(n as u32)
}

/// Runs a recurrence `p_(k+1) = (a_k x + b_k) p_k - c_k p_(k-1)` from `p_0 = 1` and `p_1`.
fn recur(n: u32, p1: f64, mut step: impl FnMut(u32, f64, f64) -> f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let (mut a, mut b) = (1.0, p1);
    for k in 1..n {
        let c = step(k, b, a);
        a = b;
        b = c;
    }
    b
}

/// `eval_legendre(n, x)`: the Legendre polynomial `P_n(x)`.
#[must_use]
pub fn eval_legendre(n: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    recur(n, x, |k, p, q| {
        (f64::from(2 * k + 1) * x * p - f64::from(k) * q) / f64::from(k + 1)
    })
}

/// `eval_chebyt(n, x)`: the Chebyshev polynomial of the first kind.
#[must_use]
pub fn eval_chebyt(n: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    recur(n, x, |_, p, q| 2.0 * x * p - q)
}

/// `eval_chebyu(n, x)`: the Chebyshev polynomial of the second kind.
#[must_use]
pub fn eval_chebyu(n: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    recur(n, 2.0 * x, |_, p, q| 2.0 * x * p - q)
}

/// `eval_chebyc(n, x)`: `C_n(x) = 2 T_n(x / 2)`.
#[must_use]
pub fn eval_chebyc(n: f64, x: f64) -> f64 {
    2.0 * eval_chebyt(n, x / 2.0)
}

/// `eval_chebys(n, x)`: `S_n(x) = U_n(x / 2)`.
#[must_use]
pub fn eval_chebys(n: f64, x: f64) -> f64 {
    eval_chebyu(n, x / 2.0)
}

/// `eval_hermite(n, x)`: the physicists' Hermite polynomial `H_n(x)`.
#[must_use]
pub fn eval_hermite(n: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    recur(n, 2.0 * x, |k, p, q| 2.0 * x * p - 2.0 * f64::from(k) * q)
}

/// `eval_hermitenorm(n, x)`: the probabilists' Hermite polynomial `He_n(x)`.
#[must_use]
pub fn eval_hermitenorm(n: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    recur(n, x, |k, p, q| x * p - f64::from(k) * q)
}

/// `eval_laguerre(n, x)`: the Laguerre polynomial `L_n(x)`.
#[must_use]
pub fn eval_laguerre(n: f64, x: f64) -> f64 {
    eval_genlaguerre(n, 0.0, x)
}

/// `eval_genlaguerre(n, alpha, x)`: the generalised Laguerre polynomial `L_n^(alpha)(x)`.
#[must_use]
pub fn eval_genlaguerre(n: f64, alpha: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    if alpha <= -1.0 {
        return f64::NAN;
    }
    recur(n, 1.0 + alpha - x, |k, p, q| {
        let kf = f64::from(k);
        ((2.0 * kf + 1.0 + alpha - x) * p - (kf + alpha) * q) / (kf + 1.0)
    })
}

/// `eval_jacobi(n, alpha, beta, x)`: the Jacobi polynomial `P_n^(alpha, beta)(x)`.
#[must_use]
pub fn eval_jacobi(n: f64, alpha: f64, beta: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    if alpha <= -1.0 || beta <= -1.0 {
        return f64::NAN;
    }
    let p1 = 0.5 * (alpha - beta) + 0.5 * (alpha + beta + 2.0) * x;
    recur(n, p1, |k, p, q| {
        let kf = f64::from(k);
        let s = 2.0 * kf + alpha + beta;
        let a1 = 2.0 * (kf + 1.0) * (kf + alpha + beta + 1.0) * s;
        let a2 = (s + 1.0) * (alpha * alpha - beta * beta);
        let a3 = s * (s + 1.0) * (s + 2.0);
        let a4 = 2.0 * (kf + alpha) * (kf + beta) * (s + 2.0);
        ((a2 + a3 * x) * p - a4 * q) / a1
    })
}

/// `eval_gegenbauer(n, alpha, x)`: the Gegenbauer (ultraspherical) polynomial `C_n^(alpha)(x)`.
#[must_use]
pub fn eval_gegenbauer(n: f64, alpha: f64, x: f64) -> f64 {
    let Some(n) = degree(n) else { return f64::NAN };
    if alpha == 0.0 {
        // the limit: 2 T_n(x) / n
        return if n == 0 {
            1.0
        } else {
            2.0 * eval_chebyt(f64::from(n), x) / f64::from(n)
        };
    }
    recur(n, 2.0 * alpha * x, |k, p, q| {
        let kf = f64::from(k);
        (2.0 * (kf + alpha) * x * p - (kf + 2.0 * alpha - 1.0) * q) / (kf + 1.0)
    })
}

/// `eval_sh_legendre(n, x)`: the shifted Legendre polynomial `P_n(2x - 1)`.
#[must_use]
pub fn eval_sh_legendre(n: f64, x: f64) -> f64 {
    eval_legendre(n, 2.0 * x - 1.0)
}

/// `eval_sh_chebyt(n, x)`: the shifted Chebyshev polynomial of the first kind `T_n(2x - 1)`.
#[must_use]
pub fn eval_sh_chebyt(n: f64, x: f64) -> f64 {
    eval_chebyt(n, 2.0 * x - 1.0)
}

/// `eval_sh_chebyu(n, x)`: the shifted Chebyshev polynomial of the second kind `U_n(2x - 1)`.
#[must_use]
pub fn eval_sh_chebyu(n: f64, x: f64) -> f64 {
    eval_chebyu(n, 2.0 * x - 1.0)
}

/// `eval_sh_jacobi(n, p, q, x)`: the shifted Jacobi polynomial `G_n(p, q, x)`.
#[must_use]
pub fn eval_sh_jacobi(n: f64, p: f64, q: f64, x: f64) -> f64 {
    let Some(deg) = degree(n) else {
        return f64::NAN;
    };
    // G_n(p, q, x) = P_n^(p - q, q - 1)(2x - 1) / binom(2n + p - 1, n)
    eval_jacobi(n, p - q, q - 1.0, 2.0 * x - 1.0)
        / super::misc::binom(2.0 * f64::from(deg) + p - 1.0, n)
}

// ---------------------------------------------------------------------------------------------------------------------
// quadrature nodes and weights

/// Nodes and weights of a Gaussian quadrature.
#[derive(Clone, Debug, PartialEq)]
pub struct Quadrature {
    /// The nodes, ascending.
    pub x: Vec<f64>,
    /// The weights.
    pub w: Vec<f64>,
}

/// Golub-Welsch: the nodes and weights from the Jacobi matrix with diagonal `a` and off-diagonal `b` and the weight integral `mu0`.
fn golub_welsch(a: &[f64], b: &[f64], mu0: f64) -> Result<Quadrature> {
    let n = a.len();
    if n == 1 {
        return Ok(Quadrature {
            x: vec![a[0]],
            w: vec![mu0],
        });
    }
    let d = NdArray::from_values(a.to_vec());
    let e = NdArray::from_values(b.to_vec());
    let (vals, vecs) =
        crate::linalg::eigh_tridiagonal(&d, &e, true, crate::linalg::Select::All, 0.0)?;
    let vecs =
        vecs.ok_or_else(|| crate::NumError::new(crate::ErrorKind::LinAlg, "no eigenvectors"))?;
    let (x, v) = (vals.to_vec(), vecs.to_vec());
    let w = (0..n).map(|i| mu0 * v[i] * v[i]).collect();
    Ok(Quadrature { x, w })
}

widened! {
    /// The values `(p_n, p_(n-1))` at every point of `x` of the recurrence `p_(k+1) = step(k, x, p_k, p_(k-1))` from `p_0 = 1` and
    /// `p_1 = first(x)`, for `n >= 1`: the operations of `recur`, at several points side by side.
    fn recur_at(
        n: usize,
        x: &[f64],
        first: impl Fn(f64) -> f64,
        step: impl Fn(u32, f64, f64, f64) -> f64,
    ) -> (Vec<f64>, Vec<f64>) {
        const L: usize = 32;
        let mut values = vec![0.0; x.len()];
        let mut before = vec![0.0; x.len()];
        for ((xs, out), out_before) in x
            .chunks(L)
            .zip(values.chunks_mut(L))
            .zip(before.chunks_mut(L))
        {
            let mut at = [0.0; L];
            at[..xs.len()].copy_from_slice(xs);
            let (mut a, mut b) = ([1.0; L], at.map(&first));
            for k in 1..n as u32 {
                let c = std::array::from_fn(|t| step(k, at[t], b[t], a[t]));
                a = b;
                b = c;
            }
            out.copy_from_slice(&b[..xs.len()]);
            out_before.copy_from_slice(&a[..xs.len()]);
        }
        (values, before)
    }
}

/// SciPy's `_gen_roots_and_weights`: the nodes are the eigenvalues of the Jacobi matrix (diagonal `a`, off-diagonal `b`; no
/// eigenvectors, so O(n^2)), improved by one Newton step with `f` (the polynomial of degree `n`) and `df` (its derivative); the
/// weights are `1 / (f_(n-1)(x) f'(x))`, both scaled by the geometric mean of their extremes so that the product keeps its digits,
/// symmetrised if asked, and normalised to the sum `mu0`.
#[allow(clippy::too_many_arguments)]
fn gen_roots_and_weights(
    n: usize,
    mu0: f64,
    a: &[f64],
    b: &[f64],
    first: impl Fn(f64) -> f64 + Copy,
    step: impl Fn(u32, f64, f64, f64) -> f64 + Copy,
    df: impl Fn(f64, f64, f64, f64) -> f64,
    symmetrize: bool,
) -> Result<Quadrature> {
    let d = NdArray::from_values(a.to_vec());
    let e = NdArray::from_values(b.to_vec());
    let mut x =
        crate::linalg::eigvalsh_tridiagonal(&d, &e, crate::linalg::Select::All, 0.0)?.to_vec();
    let nf = n as f64;
    // one pass of the recurrence gives the polynomial of degree `n` and the one below it, which make the derivative
    let (pn, pm) = recur_at(n, &x, first, step);
    let mut dy: Vec<f64> = x
        .iter()
        .zip(pn.iter().zip(&pm))
        .map(|(&xi, (&p, &q))| df(nf, xi, p, q))
        .collect();
    for ((xi, dyi), y) in x.iter_mut().zip(&dy).zip(&pn) {
        *xi -= y / dyi;
    }
    let mut fm = recur_at(n, &x, first, step).1;
    let extent = |v: &[f64]| {
        let logs = v.iter().map(|t| t.abs().ln());
        let (lo, hi) = logs.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), l| {
            (lo.min(l), hi.max(l))
        });
        ((hi + lo) / 2.0).exp()
    };
    let (sf, sd) = (extent(&fm), extent(&dy));
    fm.iter_mut().for_each(|v| *v /= sf);
    dy.iter_mut().for_each(|v| *v /= sd);
    let mut w: Vec<f64> = fm.iter().zip(&dy).map(|(p, q)| 1.0 / (p * q)).collect();
    if symmetrize {
        let (wr, xr): (Vec<f64>, Vec<f64>) = (
            w.iter().rev().copied().collect(),
            x.iter().rev().copied().collect(),
        );
        w = w.iter().zip(&wr).map(|(p, q)| (p + q) / 2.0).collect();
        x = x.iter().zip(&xr).map(|(p, q)| (p - q) / 2.0).collect();
    }
    let scale = mu0 / w.iter().sum::<f64>();
    w.iter_mut().for_each(|v| *v *= scale);
    Ok(Quadrature { x, w })
}

fn check_n(n: usize) -> Result<()> {
    if n == 0 {
        return Err(crate::NumError::new(
            crate::ErrorKind::Value,
            "n must be a positive integer.",
        ));
    }
    Ok(())
}

/// `roots_legendre(n)`: the Gauss-Legendre nodes and weights on `[-1, 1]`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_legendre(n: usize) -> Result<Quadrature> {
    check_n(n)?;
    let a = vec![0.0; n];
    let b: Vec<f64> = (1..n)
        .map(|k| k as f64 * (1.0 / (4.0 * (k * k) as f64 - 1.0)).sqrt())
        .collect();
    gen_roots_and_weights(
        n,
        2.0,
        &a,
        &b,
        |x| x,
        |k, x, p, q| (f64::from(2 * k + 1) * x * p - f64::from(k) * q) / f64::from(k + 1),
        |n, x, p, q| (-n * x * p + n * q) / (1.0 - x * x),
        true,
    )
}

/// `roots_sh_legendre(n)`: the nodes and weights on `[0, 1]`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_sh_legendre(n: usize) -> Result<Quadrature> {
    let q = roots_legendre(n)?;
    Ok(Quadrature {
        x: q.x.iter().map(|x| (x + 1.0) / 2.0).collect(),
        w: q.w.iter().map(|w| w / 2.0).collect(),
    })
}

/// `roots_chebyt(n)`: the Gauss-Chebyshev nodes and weights (first kind) on `[-1, 1]`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_chebyt(n: usize) -> Result<Quadrature> {
    check_n(n)?;
    let nf = n as f64;
    let mut x: Vec<f64> = (0..n)
        .map(|k| super::gamma::cospi((2.0 * (n - k) as f64 - 1.0) / (2.0 * nf)))
        .collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(Quadrature {
        x,
        w: vec![PI / nf; n],
    })
}

/// `roots_chebyu(n)`: the Gauss-Chebyshev nodes and weights of the second kind.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_chebyu(n: usize) -> Result<Quadrature> {
    check_n(n)?;
    let nf = n as f64;
    let mut pairs: Vec<(f64, f64)> = (1..=n)
        .map(|k| {
            let t = k as f64 * PI / (nf + 1.0);
            (t.cos(), PI / (nf + 1.0) * t.sin().powi(2))
        })
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(Quadrature {
        x: pairs.iter().map(|p| p.0).collect(),
        w: pairs.iter().map(|p| p.1).collect(),
    })
}

/// `roots_chebyc(n)`: nodes and weights for `C_n` on `[-2, 2]`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_chebyc(n: usize) -> Result<Quadrature> {
    let q = roots_chebyt(n)?;
    Ok(Quadrature {
        x: q.x.iter().map(|x| 2.0 * x).collect(),
        w: q.w.iter().map(|w| 2.0 * w).collect(),
    })
}

/// `roots_chebys(n)`: nodes and weights for `S_n` on `[-2, 2]`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_chebys(n: usize) -> Result<Quadrature> {
    let q = roots_chebyu(n)?;
    Ok(Quadrature {
        x: q.x.iter().map(|x| 2.0 * x).collect(),
        w: q.w.iter().map(|w| 2.0 * w).collect(),
    })
}

/// `roots_hermite(n)`: the Gauss-Hermite nodes and weights for the weight `e^(-x^2)`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_hermite(n: usize) -> Result<Quadrature> {
    check_n(n)?;
    if n > 150 {
        // SciPy switches to the asymptotic method here
        let (x, w) = super::hermite_asy::roots_hermite_asy(n);
        return Ok(Quadrature { x, w });
    }
    let b: Vec<f64> = (1..n).map(|k| (k as f64 / 2.0).sqrt()).collect();
    gen_roots_and_weights(
        n,
        PI.sqrt(),
        &vec![0.0; n],
        &b,
        |x| 2.0 * x,
        |k, x, p, q| 2.0 * x * p - 2.0 * f64::from(k) * q,
        |n, _, _, q| 2.0 * n * q,
        true,
    )
}

/// `roots_hermitenorm(n)`: the probabilists' Gauss-Hermite nodes and weights for the weight `e^(-x^2/2)`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_hermitenorm(n: usize) -> Result<Quadrature> {
    check_n(n)?;
    let b: Vec<f64> = (1..n).map(|k| (k as f64).sqrt()).collect();
    let mut q = golub_welsch(&vec![0.0; n], &b, (2.0 * PI).sqrt())?;
    let half = n / 2;
    for i in 0..half {
        let m = 0.5 * (q.x[n - 1 - i] - q.x[i]);
        q.x[i] = -m;
        q.x[n - 1 - i] = m;
    }
    if n % 2 == 1 {
        q.x[half] = 0.0;
    }
    Ok(q)
}

/// `roots_genlaguerre(n, alpha)`: the Gauss-generalised-Laguerre nodes and weights for the weight `x^alpha e^-x`.
///
/// # Errors
/// `ValueError` for `n < 1` or `alpha <= -1`.
pub fn roots_genlaguerre(n: usize, alpha: f64) -> Result<Quadrature> {
    check_n(n)?;
    if alpha <= -1.0 {
        return Err(crate::NumError::new(
            crate::ErrorKind::Value,
            "alpha must be greater than -1.",
        ));
    }
    let mu0 = gamma(alpha + 1.0);
    if n == 1 {
        return Ok(Quadrature {
            x: vec![alpha + 1.0],
            w: vec![mu0],
        });
    }
    let a: Vec<f64> = (0..n).map(|k| 2.0 * k as f64 + alpha + 1.0).collect();
    let b: Vec<f64> = (1..n)
        .map(|k| -(k as f64 * (k as f64 + alpha)).sqrt())
        .collect();
    gen_roots_and_weights(
        n,
        mu0,
        &a,
        &b,
        |x| 1.0 + alpha - x,
        |k, x, p, q| {
            let kf = f64::from(k);
            ((2.0 * kf + 1.0 + alpha - x) * p - (kf + alpha) * q) / (kf + 1.0)
        },
        |n, x, p, q| (n * p - (n + alpha) * q) / x,
        false,
    )
}

/// `roots_laguerre(n)`: the Gauss-Laguerre nodes and weights for the weight `e^-x`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_laguerre(n: usize) -> Result<Quadrature> {
    roots_genlaguerre(n, 0.0)
}

/// `roots_jacobi(n, alpha, beta)`: the Gauss-Jacobi nodes and weights for the weight `(1 - x)^alpha (1 + x)^beta`.
///
/// # Errors
/// `ValueError` for `n < 1` or `alpha` or `beta` not above `-1`.
pub fn roots_jacobi(n: usize, alpha: f64, beta: f64) -> Result<Quadrature> {
    check_n(n)?;
    if alpha <= -1.0 || beta <= -1.0 {
        return Err(crate::NumError::new(
            crate::ErrorKind::Value,
            "alpha and beta must be greater than -1.",
        ));
    }
    if alpha == 0.0 && beta == 0.0 {
        return roots_legendre(n);
    }
    let ab = alpha + beta;
    let a: Vec<f64> = (0..n)
        .map(|k| {
            let kf = k as f64;
            if k == 0 {
                (beta - alpha) / (ab + 2.0)
            } else {
                (beta * beta - alpha * alpha) / ((2.0 * kf + ab) * (2.0 * kf + ab + 2.0))
            }
        })
        .collect();
    let b: Vec<f64> = (1..n)
        .map(|k| {
            let kf = k as f64;
            let num = 4.0 * kf * (kf + alpha) * (kf + beta) * (kf + ab);
            let den = (2.0 * kf + ab).powi(2) * (2.0 * kf + ab + 1.0) * (2.0 * kf + ab - 1.0);
            (num / den).sqrt()
        })
        .collect();
    let mu0 = 2.0_f64.powf(ab + 1.0)
        * (gammaln(alpha + 1.0) + gammaln(beta + 1.0) - gammaln(ab + 2.0)).exp();
    let mut q = golub_welsch(&a, &b, mu0)?;
    if alpha == beta {
        let (m, half) = (q.x.len(), q.x.len() / 2);
        for i in 0..half {
            let v = 0.5 * (q.x[m - 1 - i] - q.x[i]);
            q.x[i] = -v;
            q.x[m - 1 - i] = v;
        }
        if m % 2 == 1 {
            q.x[half] = 0.0;
        }
    }
    Ok(q)
}

/// `roots_gegenbauer(n, alpha)`: the Gauss-Gegenbauer nodes and weights for the weight `(1 - x^2)^(alpha - 1/2)`.
///
/// # Errors
/// `ValueError` for `n < 1` or `alpha <= -1/2`.
pub fn roots_gegenbauer(n: usize, alpha: f64) -> Result<Quadrature> {
    if alpha <= -0.5 {
        return Err(crate::NumError::new(
            crate::ErrorKind::Value,
            "alpha must be greater than -0.5.",
        ));
    }
    roots_jacobi(n, alpha - 0.5, alpha - 0.5)
}

/// `lqn(n, x)`: the Legendre functions of the second kind `Q_0..Q_n` and their derivatives at real `x` (`|x| != 1`).
#[must_use]
pub fn lqn(n: usize, x: f64) -> (Vec<f64>, Vec<f64>) {
    let mut q = vec![0.0; n + 1];
    let mut dq = vec![0.0; n + 1];
    if x.abs() == 1.0 || x.is_nan() {
        return (vec![f64::NAN; n + 1], vec![f64::NAN; n + 1]);
    }
    q[0] = 0.5 * ((1.0 + x) / (1.0 - x)).abs().ln();
    if n >= 1 {
        q[1] = x * q[0] - 1.0;
    }
    if x.abs() < 1.0 {
        for k in 1..n {
            let kf = k as f64;
            q[k + 1] = ((2.0 * kf + 1.0) * x * q[k] - kf * q[k - 1]) / (kf + 1.0);
        }
    } else if n >= 1 {
        // beyond 1 the upward recurrence is unstable (Q_n is the minimal solution): recur downwards and scale to Q_0
        let top = n + 80;
        let (mut hi, mut cur) = (0.0, 1e-250);
        let mut vals = vec![0.0; top + 1];
        vals[top] = cur;
        for k in (1..=top).rev() {
            let kf = k as f64;
            let below = ((2.0 * kf + 1.0) * x * cur - (kf + 1.0) * hi) / kf;
            hi = cur;
            cur = below;
            vals[k - 1] = cur;
        }
        let scale = q[0] / vals[0];
        for k in 0..=n {
            q[k] = vals[k] * scale;
        }
    }
    dq[0] = 1.0 / (1.0 - x * x);
    for k in 1..=n {
        let kf = k as f64;
        dq[k] = kf * (q[k - 1] - x * q[k]) / (1.0 - x * x);
    }
    (q, dq)
}

/// `roots_sh_chebyt(n)`: the nodes and weights for the shifted Chebyshev polynomials of the first kind, on `[0, 1]`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_sh_chebyt(n: usize) -> Result<Quadrature> {
    let q = roots_chebyt(n)?;
    Ok(Quadrature {
        x: q.x.iter().map(|x| (x + 1.0) / 2.0).collect(),
        w: q.w,
    })
}

/// `roots_sh_chebyu(n)`: the nodes and weights for the shifted Chebyshev polynomials of the second kind, on `[0, 1]`.
///
/// # Errors
/// `ValueError` for `n < 1`.
pub fn roots_sh_chebyu(n: usize) -> Result<Quadrature> {
    let q = roots_chebyu(n)?;
    Ok(Quadrature {
        x: q.x.iter().map(|x| (x + 1.0) / 2.0).collect(),
        w: q.w.iter().map(|w| w / 4.0).collect(),
    })
}

/// `roots_sh_jacobi(n, p1, q1)`: the nodes and weights for the shifted Jacobi polynomials, on `[0, 1]`.
///
/// # Errors
/// `ValueError` for `n < 1` or `q1 <= 0` or `p1 - q1 <= -1`.
pub fn roots_sh_jacobi(n: usize, p1: f64, q1: f64) -> Result<Quadrature> {
    if p1 - q1 <= -1.0 || q1 <= 0.0 {
        return Err(crate::NumError::new(
            crate::ErrorKind::Value,
            "(p - q) must be greater than -1, and q must be greater than 0.",
        ));
    }
    let q = roots_jacobi(n, p1 - q1, q1 - 1.0)?;
    let scale = 2.0_f64.powf(p1);
    Ok(Quadrature {
        x: q.x.iter().map(|x| (x + 1.0) / 2.0).collect(),
        w: q.w.iter().map(|w| w / scale).collect(),
    })
}

#[cfg(test)]
mod recur_at_tests {
    use super::*;

    #[test]
    fn points_side_by_side_have_the_bits_of_eval_legendre() {
        let x: Vec<f64> = (0..21).map(|i| f64::from(i) / 10.5 - 1.0).collect();
        for n in [1, 2, 7, 90] {
            let (p, q) = recur_at(
                n,
                &x,
                |x| x,
                |k, x, p, q| (f64::from(2 * k + 1) * x * p - f64::from(k) * q) / f64::from(k + 1),
            );
            for (i, &x) in x.iter().enumerate() {
                assert_eq!(p[i].to_bits(), eval_legendre(n as f64, x).to_bits());
                assert_eq!(q[i].to_bits(), eval_legendre(n as f64 - 1.0, x).to_bits());
            }
        }
    }
}
