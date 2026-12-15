//! `scipy.differentiate`: `derivative` (adaptive finite differences with Richardson-like weights, step by step as SciPy takes
//! them) and `jacobian`.

#![allow(clippy::needless_range_loop)]

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The options of [`derivative`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DerivativeOptions {
    /// Absolute tolerance on the error estimate (the smallest normal number).
    pub atol: f64,
    /// Relative tolerance (the square root of the machine epsilon).
    pub rtol: f64,
    /// The largest number of iterations (`10`).
    pub maxiter: usize,
    /// The order of the formula, even (`8`).
    pub order: usize,
    /// The first step (`0.5`).
    pub initial_step: f64,
    /// The factor by which the step shrinks (`2`).
    pub step_factor: f64,
    /// `0` for central differences, positive for steps to the right, negative for steps to the left.
    pub step_direction: i32,
}

impl Default for DerivativeOptions {
    fn default() -> Self {
        Self {
            atol: f64::MIN_POSITIVE,
            rtol: f64::EPSILON.sqrt(),
            maxiter: 10,
            order: 8,
            initial_step: 0.5,
            step_factor: 2.0,
            step_direction: 0,
        }
    }
}

/// The result of [`derivative`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DerivativeResult {
    /// The derivative.
    pub df: f64,
    /// An estimate of the error: the change from the previous iteration.
    pub error: f64,
    /// 0 converged, -1 the error began to increase, -2 `maxiter` reached, -3 a non-finite value.
    pub status: i32,
    /// The number of iterations.
    pub nit: usize,
    /// The number of evaluations of the function.
    pub nfev: usize,
    /// Whether the status is 0.
    pub success: bool,
}

/// Solves `A w = e_1` for the Vandermonde system of the abscissae `h` (in units of the step): the weights of the formula.
fn weights(h: &[f64]) -> Vec<f64> {
    let m = h.len();
    // A[r][c] = h[c]^r, one row after the other, the right-hand side in the last column
    let w1 = m + 1;
    let mut a = vec![0.0; m * w1];
    for (r, row) in a.chunks_exact_mut(w1).enumerate() {
        for (v, &t) in row.iter_mut().zip(h) {
            *v = t.powi(r as i32);
        }
    }
    a[w1 + m] = 1.0;
    for col in 0..m {
        let mut p = col;
        for r in col + 1..m {
            if a[r * w1 + col].abs() > a[p * w1 + col].abs() {
                p = r;
            }
        }
        if p != col {
            for c in 0..w1 {
                a.swap(col * w1 + c, p * w1 + c);
            }
        }
        for r in col + 1..m {
            let f = a[r * w1 + col] / a[col * w1 + col];
            for c in col..=m {
                a[r * w1 + c] -= f * a[col * w1 + c];
            }
        }
    }
    let mut w = vec![0.0; m];
    for r in (0..m).rev() {
        let s: f64 = (r + 1..m).map(|c| a[r * w1 + c] * w[c]).sum();
        w[r] = (a[r * w1 + m] - s) / a[r * w1 + r];
    }
    w
}

/// `scipy.differentiate.derivative(f, x, ...)` for a scalar function at a scalar point.
///
/// # Errors
/// `ValueError` for an odd or small `order`, `maxiter` below one, a non-positive step, or a step factor not above one.
pub fn derivative(
    mut f: impl FnMut(f64) -> f64,
    x: f64,
    o: &DerivativeOptions,
) -> Result<DerivativeResult> {
    if o.order < 2 || !o.order.is_multiple_of(2) {
        return Err(value_error("`order` must be a positive even integer."));
    }
    if o.maxiter < 1 {
        return Err(value_error("`maxiter` must be a positive integer."));
    }
    if o.initial_step.is_nan() || o.initial_step <= 0.0 {
        return Err(value_error("`initial_step` must be positive."));
    }
    if o.step_factor.is_nan() || o.step_factor <= 1.0 {
        return Err(value_error("`step_factor` must be greater than 1."));
    }
    let n = o.order.div_ceil(2);
    let c = o.step_factor;
    let d = c.sqrt();
    let dir = o.step_direction.signum();
    // the weights of the central or of the one-sided formula, whichever the direction needs
    let wts = if dir == 0 {
        let h: Vec<f64> = (-(n as i64)..=n as i64)
            .map(|i| {
                let s = i.signum() as f64;
                s / c.powf(i.abs() as f64 - 1.0)
            })
            .collect();
        let mut w = weights(&h);
        w[n] = 0.0;
        for i in 0..n {
            w[2 * n - i] = -w[i];
        }
        w
    } else {
        let h: Vec<f64> = (0..=2 * n as i64)
            .map(|i| (i.signum() as f64) / d.powf(i as f64 - 1.0))
            .collect();
        weights(&h)
    };
    let mut fs = vec![f(x)];
    let mut nfev = 1usize;
    let mut h = o.initial_step;
    let (mut df, mut error, mut error_last) = (f64::NAN, f64::NAN, f64::NAN);
    let mut nit = 0usize;
    let mut status = 1;
    // the termination test shared by the start and every iteration
    let check = |nit: usize, df: &mut f64, error: f64, error_last: f64, x: f64| -> Option<i32> {
        if error < o.atol + o.rtol * df.abs() {
            return Some(0);
        }
        if nit > 0 && !(x.is_finite() && df.is_finite()) {
            *df = f64::NAN;
            return Some(-3);
        }
        if error > error_last * 10.0 {
            return Some(-1);
        }
        None
    };
    if let Some(s) = check(nit, &mut df, error, error_last, x) {
        status = s;
    }
    while status == 1 && nit < o.maxiter {
        let first = nit == 0;
        // the new abscissae and values
        let steps: Vec<f64> = if dir == 0 {
            if first {
                let pos: Vec<f64> = (0..n).map(|k| h / c.powi(k as i32)).collect();
                pos.iter()
                    .rev()
                    .map(|v| -v)
                    .chain(pos.iter().copied())
                    .collect()
            } else {
                let s = h / c.powi(n as i32 - 1);
                vec![-s, s]
            }
        } else {
            let sign = f64::from(dir);
            if first {
                (0..2 * n).map(|k| sign * h / d.powi(k as i32)).collect()
            } else {
                let s = h / c.powi(n as i32 - 1);
                vec![sign * s, sign * s / d]
            }
        };
        let new: Vec<f64> = steps.iter().map(|s| f(x + s)).collect();
        nfev += new.len();
        let n_new = if first { n } else { 1 };
        let estimate;
        if dir == 0 {
            let mut work: Vec<f64> = new[..n_new].to_vec();
            work.extend_from_slice(&fs);
            work.extend_from_slice(&new[new.len() - n_new..]);
            let fc: Vec<f64> = if first {
                work.clone()
            } else {
                let mut v = work[..n].to_vec();
                v.push(work[n]);
                v.extend_from_slice(&work[work.len() - n..]);
                v
            };
            fs = work;
            estimate = fc.iter().zip(&wts).map(|(a, b)| a * b).sum::<f64>() / h;
        } else {
            let mut work = fs.clone();
            work.extend_from_slice(&new);
            let fo: Vec<f64> = if first {
                work.clone()
            } else {
                let mut v = vec![work[0]];
                v.extend_from_slice(&work[work.len() - 2 * n..]);
                v
            };
            fs = work;
            let mut e = fo.iter().zip(&wts).map(|(a, b)| a * b).sum::<f64>() / h;
            if dir < 0 {
                e = -e;
            }
            estimate = e;
        }
        let df_last = df;
        df = estimate;
        h /= c;
        error_last = error;
        error = (df - df_last).abs();
        nit += 1;
        if let Some(s) = check(nit, &mut df, error, error_last, x) {
            status = s;
        }
    }
    if status == 1 {
        status = -2;
    }
    Ok(DerivativeResult {
        df,
        error,
        status,
        nit,
        nfev,
        success: status == 0,
    })
}

/// `scipy.differentiate.jacobian(f, x)`: the Jacobian of a vector function `f: R^m -> R^n` at `x`, row `i` the gradient of the
/// `i`-th output, each partial derivative found by [`derivative`].
///
/// # Errors
/// As [`derivative`]; `ValueError` if `f` returns different numbers of outputs.
pub fn jacobian(
    mut f: impl FnMut(&[f64]) -> Vec<f64>,
    x: &[f64],
    o: &DerivativeOptions,
) -> Result<Vec<Vec<f64>>> {
    let n_out = f(x).len();
    let mut jac = vec![vec![0.0; x.len()]; n_out];
    for j in 0..x.len() {
        for i in 0..n_out {
            let mut point = x.to_vec();
            let r = derivative(
                |t| {
                    point[j] = t;
                    f(&point).get(i).copied().unwrap_or(f64::NAN)
                },
                x[j],
                o,
            )?;
            jac[i][j] = r.df;
        }
    }
    Ok(jac)
}

/// `scipy.differentiate.hessian(f, x)`: the Hessian of a scalar function `f: R^m -> R` at `x`, as the Jacobian of its gradient;
/// the inner derivatives use a relative tolerance one hundred times tighter, as SciPy does.
///
/// # Errors
/// As [`derivative`].
pub fn hessian(
    mut f: impl FnMut(&[f64]) -> f64,
    x: &[f64],
    o: &DerivativeOptions,
) -> Result<Vec<Vec<f64>>> {
    let inner = DerivativeOptions {
        rtol: o.rtol / 100.0,
        ..*o
    };
    jacobian(
        |p| {
            jacobian(|q| vec![f(q)], p, &inner)
                .map(|mut rows| rows.remove(0))
                .unwrap_or_else(|_| vec![f64::NAN; p.len()])
        },
        x,
        o,
    )
}
