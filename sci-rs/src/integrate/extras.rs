//! `newton_cotes`, the vector-valued adaptive `quad_vec`, `tanhsinh` quadrature and `nsum` of `scipy.integrate`.
//!
//! `tanhsinh` and `nsum` reach the same values as SciPy's routines by their own schedules (the double-exponential rule with
//! levels of halved step; Euler-Maclaurin for the tail of an infinite sum), so the digits agree with SciPy's to its tolerance, not
//! its node sets or evaluation counts.

#![allow(clippy::needless_range_loop, clippy::cast_precision_loss)]

use std::f64::consts::PI;

use num_rs::ndarray::NdArray;

use super::gk_nodes::{WG21, WGK21, XGK21};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.integrate.newton_cotes(rn, equal)`: the weights `an` and the error coefficient `B_N` of the Newton-Cotes formula on the
/// sample positions `rn` (equally spaced `0..=N` when `equal`; otherwise `rn` must start at 0 and end at `N`).
///
/// # Errors
/// `ValueError` if the positions do not start at 0 and end at `N`.
pub fn newton_cotes(rn: &[f64], equal: bool) -> Result<(Vec<f64>, f64)> {
    let n = rn.len().saturating_sub(1);
    let positions: Vec<f64> = if equal {
        (0..=n).map(|i| i as f64).collect()
    } else {
        rn.to_vec()
    };
    let is_equal = equal || positions.windows(2).all(|w| w[1] - w[0] == 1.0);
    if positions[0] != 0.0 || positions[n] != n as f64 {
        return Err(value_error(
            "The sample positions must start at 0 and end at N",
        ));
    }
    let nf = n as f64;
    let yi: Vec<f64> = positions.iter().map(|r| r / nf).collect();
    let ti: Vec<f64> = yi.iter().map(|y| 2.0 * y - 1.0).collect();
    // C[i][j] = ti[j]^i
    let c: Vec<f64> = (0..=n)
        .flat_map(|i| ti.iter().map(move |t| t.powi(i as i32)))
        .collect();
    let cm = NdArray::from_vec(c.clone(), &[n + 1, n + 1])?;
    let mut cinv = crate::linalg::inv(&cm)?.to_vec();
    let m = n + 1;
    let mul = |a: &[f64], b: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; m * m];
        for i in 0..m {
            for k in 0..m {
                let v = a[i * m + k];
                for j in 0..m {
                    out[i * m + j] += v * b[k * m + j];
                }
            }
        }
        out
    };
    for _ in 0..2 {
        let cic = mul(&mul(&cinv, &c), &cinv);
        cinv = cinv.iter().zip(&cic).map(|(a, b)| 2.0 * a - b).collect();
    }
    let vec_: Vec<f64> = (0..=n).step_by(2).map(|i| 2.0 / (i as f64 + 1.0)).collect();
    let ai: Vec<f64> = (0..m)
        .map(|r| {
            (0..vec_.len())
                .map(|k| cinv[r * m + 2 * k] * vec_[k])
                .sum::<f64>()
                * (nf / 2.0)
        })
        .collect();
    let (mut bn, power) = if n.is_multiple_of(2) && is_equal {
        (nf / (nf + 3.0), n + 2)
    } else {
        (nf / (nf + 2.0), n + 1)
    };
    bn -= yi
        .iter()
        .zip(&ai)
        .map(|(y, a)| y.powi(power as i32) * a)
        .sum::<f64>();
    let fac = (power as f64 * nf.ln() - crate::special::gammaln(power as f64 + 1.0)).exp();
    Ok((ai, bn * fac))
}

/// The Gauss-Kronrod 21-point estimate of the integral of a vector function over `[a, b]` and the error (2-norm of the difference
/// with the 10-point Gauss estimate).
fn gk21(f: &mut dyn FnMut(f64) -> Vec<f64>, a: f64, b: f64) -> (Vec<f64>, f64) {
    let (c, hl) = (0.5 * (a + b), 0.5 * (b - a));
    let fc = f(c);
    let dim = fc.len();
    let mut k: Vec<f64> = fc.iter().map(|v| v * WGK21[10]).collect();
    let mut g = vec![0.0; dim];
    for j in 0..10 {
        let dx = hl * XGK21[j];
        let (f1, f2) = (f(c - dx), f(c + dx));
        for i in 0..dim {
            let s = f1[i] + f2[i];
            k[i] += WGK21[j] * s;
            g[i] += WG21[j] * s;
        }
    }
    let err = k
        .iter()
        .zip(&g)
        .map(|(x, y)| ((x - y) * hl).powi(2))
        .sum::<f64>()
        .sqrt();
    (k.iter().map(|v| v * hl).collect(), err)
}

/// `scipy.integrate.quad_vec(f, a, b, epsabs, epsrel, limit)`: the integral of a vector-valued function by globally adaptive
/// Gauss-Kronrod quadrature, with the 2-norm; returns the integral and the error estimate.
///
/// # Errors
/// `ValueError` for non-finite limits, or when `limit` subdivisions do not reach the tolerance.
pub fn quad_vec(
    mut f: impl FnMut(f64) -> Vec<f64>,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
) -> Result<(Vec<f64>, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return Err(value_error(
            "infinite limits are not supported by this port",
        ));
    }
    let (v0, e0) = gk21(&mut f, a, b);
    let mut parts: Vec<(f64, f64, Vec<f64>, f64)> = vec![(a, b, v0, e0)];
    for _ in 0..limit {
        let total: Vec<f64> = (0..parts[0].2.len())
            .map(|i| parts.iter().map(|p| p.2[i]).sum())
            .collect();
        let err: f64 = parts.iter().map(|p| p.3).sum();
        let norm = total.iter().map(|v| v * v).sum::<f64>().sqrt();
        if err <= epsabs.max(epsrel * norm) {
            return Ok((total, err));
        }
        let worst = (0..parts.len())
            .max_by(|&i, &j| parts[i].3.total_cmp(&parts[j].3))
            .unwrap_or(0);
        let (lo, hi, _, _) = parts.swap_remove(worst);
        let mid = 0.5 * (lo + hi);
        let (v1, e1) = gk21(&mut f, lo, mid);
        let (v2, e2) = gk21(&mut f, mid, hi);
        parts.push((lo, mid, v1, e1));
        parts.push((mid, hi, v2, e2));
    }
    Err(value_error("Subdivision limit reached"))
}

/// The result of [`tanhsinh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TanhSinh {
    /// The integral.
    pub integral: f64,
    /// An estimate of the error: the change of the last level.
    pub error: f64,
    /// The number of levels.
    pub nit: usize,
    /// The number of function evaluations.
    pub nfev: usize,
}

/// `scipy.integrate.tanhsinh(f, a, b)`: the integral by the tanh-sinh (double-exponential) rule, endpoints singularities allowed;
/// `a` and `b` may be infinite.
///
/// # Errors
/// `ValueError` for `a` or `b` NaN.
pub fn tanhsinh(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    rtol: f64,
    maxlevel: usize,
) -> Result<TanhSinh> {
    if a.is_nan() || b.is_nan() {
        return Err(value_error("limits must not be NaN"));
    }
    if a == b {
        return Ok(TanhSinh {
            integral: 0.0,
            error: 0.0,
            nit: 0,
            nfev: 0,
        });
    }
    if a > b {
        let r = tanhsinh(f, b, a, rtol, maxlevel)?;
        return Ok(TanhSinh {
            integral: -r.integral,
            ..r
        });
    }
    // the abscissa and weight at parameter t, for the finite and the infinite cases
    let node = |t: f64| -> Vec<(f64, f64)> {
        let u = 0.5 * PI * t.sinh();
        let w0 = 0.5 * PI * t.cosh();
        if a.is_finite() && b.is_finite() {
            let half = 0.5 * (b - a);
            let d = half * 2.0 / ((2.0 * u.abs()).exp() + 1.0); // the distance of the node from the nearer end
            let w = half * w0 / u.cosh().powi(2);
            let x = if t >= 0.0 { b - d } else { a + d };
            vec![(x, w)]
        } else if a.is_finite() {
            let e = u.exp();
            vec![(a + e, w0 * e)]
        } else if b.is_finite() {
            let e = u.exp();
            vec![(b - e, w0 * e)]
        } else {
            vec![(u.sinh(), w0 * u.cosh())]
        }
    };
    let mut nfev = 0usize;
    let mut eval = |t: f64, f: &mut dyn FnMut(f64) -> f64| -> f64 {
        node(t)
            .iter()
            .map(|&(x, w)| {
                if !(w.is_finite() && w > 0.0) {
                    return 0.0;
                }
                nfev += 1;
                let v = f(x);
                if v.is_finite() { v * w } else { 0.0 }
            })
            .sum()
    };
    let tmax = 6.5;
    let mut h = 1.0;
    // level 0: the nodes at integer multiples of h
    let mut sum = 0.0;
    let mut k = -(tmax / h) as i64;
    while (k as f64) * h <= tmax {
        sum += eval(k as f64 * h, &mut f);
        k += 1;
    }
    let mut prev = sum * h;
    let (mut est, mut err) = (prev, f64::INFINITY);
    let mut level = 0;
    while level < maxlevel {
        level += 1;
        h /= 2.0;
        // the new nodes are the odd multiples of the new h
        let mut add = 0.0;
        let mut j = 0i64;
        let kmax = (tmax / h) as i64;
        while 2 * j < kmax {
            let t = (2 * j + 1) as f64 * h;
            add += eval(t, &mut f) + eval(-t, &mut f);
            j += 1;
        }
        est = 0.5 * prev + add * h;
        err = (est - prev).abs();
        if err <= rtol * est.abs() && level >= 3 {
            break;
        }
        prev = est;
    }
    Ok(TanhSinh {
        integral: est,
        error: err,
        nit: level,
        nfev,
    })
}

/// `scipy.integrate.nsum(f, a, b, step)`: the sum of `f(a), f(a + step), ...` up to `b` (which may be infinite), by direct
/// summation for a finite range and the Euler-Maclaurin tail for an infinite one.
///
/// # Errors
/// `ValueError` for a non-positive step, `a > b`, or a finite range of more than `maxterms` terms.
pub fn nsum(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    step: f64,
    maxterms: usize,
) -> Result<f64> {
    if step <= 0.0 || !a.is_finite() || b.is_nan() {
        return Err(value_error("step must be positive and a finite"));
    }
    if a > b {
        return Err(value_error("a must not exceed b"));
    }
    if b.is_finite() {
        let count = ((b - a) / step + 1e-9).floor() as usize + 1;
        if count > maxterms {
            return Err(value_error("the range has more terms than maxterms"));
        }
        return Ok((0..count).map(|k| f(a + k as f64 * step)).sum());
    }
    // a head of terms by direct summation, then the tail by Euler-Maclaurin about the first term after the head
    let head = 64usize;
    let mut total: f64 = (0..head).map(|k| f(a + k as f64 * step)).sum();
    let x0 = a + head as f64 * step;
    let integral = tanhsinh(&mut f, x0, f64::INFINITY, 1e-14, 12)?.integral / step;
    total += integral + 0.5 * f(x0);
    // - sum_j B_2j / (2j)! f^(2j-1)(x0) step^(2j-1)
    let bernoulli = [1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0];
    let mut fact = 1.0;
    for (j, bj) in bernoulli.iter().enumerate() {
        let order = 2 * (j + 1);
        fact *= ((order - 1) * order) as f64;
        let opts = crate::differentiate::DerivativeOptions {
            order: 8,
            initial_step: 0.1 * x0.abs().max(1.0),
            ..Default::default()
        };
        let mut deriv = 0.0;
        // the (2j-1)-th derivative, by repeated differentiation of the numerical derivative
        deriv += nth_derivative(&mut f, x0, order - 1, &opts);
        total -= bj / fact * deriv * step.powi(order as i32 - 1);
    }
    Ok(total)
}

fn nth_derivative(
    f: &mut dyn FnMut(f64) -> f64,
    x: f64,
    n: usize,
    opts: &crate::differentiate::DerivativeOptions,
) -> f64 {
    if n == 0 {
        return f(x);
    }
    if n == 1 {
        return crate::differentiate::derivative(f, x, opts).map_or(0.0, |r| r.df);
    }
    // central differences of the (n-1)-th derivative with a step that keeps the error small for smooth tails
    let h = opts.initial_step * 0.5;
    let up = nth_derivative(f, x + h, n - 1, opts);
    let down = nth_derivative(f, x - h, n - 1, opts);
    (up - down) / (2.0 * h)
}
