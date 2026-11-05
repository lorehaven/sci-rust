//! The quasi-Newton solvers of `scipy.optimize` for `F(x) = 0`: `broyden1`, `broyden2`, `anderson`, `diagbroyden`, `linearmixing`
//! and `excitingmixing`, with SciPy's termination test and Armijo line search (`nonlin_solve`).

#![allow(clippy::needless_range_loop)]

use super::linesearch_armijo::scalar_search_armijo;
use crate::{ErrorKind, NumError, Result};

fn runtime(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Runtime, message)
}

/// The Jacobian approximation of [`nonlin_solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NonlinMethod {
    /// `broyden1`: Broyden's good method.
    Broyden1,
    /// `broyden2`: Broyden's bad method.
    Broyden2,
    /// `anderson` with `M` stored differences and the regularisation `w0`.
    Anderson {
        /// The number of previous iterates used.
        m: usize,
        /// The regularisation of the least-squares problem.
        w0: f64,
    },
    /// `diagbroyden`: a diagonal Jacobian.
    DiagBroyden,
    /// `linearmixing`: a fixed scalar Jacobian.
    LinearMixing,
    /// `excitingmixing` with the largest tuning parameter.
    ExcitingMixing {
        /// The upper bound of the per-component parameters.
        alphamax: f64,
    },
}

/// The options of [`nonlin_solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonlinOptions {
    /// The initial Jacobian parameter (the Jacobian is `-1/alpha`); `None` scales it from the first residual.
    pub alpha: Option<f64>,
    /// Stop when `max |F| <= f_tol` (and the relative and step tests hold); `eps^(1/3)` by default.
    pub f_tol: f64,
    /// Stop when `max |F| <= f_rtol * max |F0|`.
    pub f_rtol: f64,
    /// Stop when `max |dx| <= x_tol`.
    pub x_tol: f64,
    /// Stop when `max |dx| <= x_rtol * max |x|`.
    pub x_rtol: f64,
    /// The largest number of iterations (`100 (n + 1)` when `None`).
    pub maxiter: Option<usize>,
    /// Whether to search along the step (Armijo).
    pub line_search: bool,
}

impl Default for NonlinOptions {
    fn default() -> Self {
        Self {
            alpha: None,
            f_tol: f64::EPSILON.cbrt(),
            f_rtol: f64::INFINITY,
            x_tol: f64::INFINITY,
            x_rtol: f64::INFINITY,
            maxiter: None,
            line_search: true,
        }
    }
}

type Dense = Vec<Vec<f64>>;

fn maxnorm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn matvec(m: &Dense, v: &[f64]) -> Vec<f64> {
    m.iter().map(|r| dot(r, v)).collect()
}

fn rmatvec(m: &Dense, v: &[f64]) -> Vec<f64> {
    let n = m.first().map_or(0, Vec::len);
    let mut out = vec![0.0; n];
    for (r, vi) in m.iter().zip(v) {
        for (o, x) in out.iter_mut().zip(r) {
            *o += x * vi;
        }
    }
    out
}

fn solve_dense(a: &Dense, b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a
        .iter()
        .zip(b)
        .map(|(r, bi)| r.iter().copied().chain([*bi]).collect())
        .collect();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[piv][c] == 0.0 {
            return None;
        }
        m.swap(c, piv);
        for r in c + 1..n {
            let f = m[r][c] / m[c][c];
            for k in c..=n {
                m[r][k] -= f * m[c][k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| m[r][k] * x[k]).sum();
        x[r] = (m[r][n] - s) / m[r][r];
    }
    Some(x)
}

enum State {
    Gm(Dense),
    Anderson {
        dx: Vec<Vec<f64>>,
        df: Vec<Vec<f64>>,
        a: Dense,
    },
    Diag(Vec<f64>),
    Linear,
    Exciting(Vec<f64>),
}

/// `scipy.optimize.nonlin.nonlin_solve(F, x0, jacobian=method)`: the root of `F`.
///
/// # Errors
/// `RuntimeError` (`NoConvergence`) if `maxiter` is reached; `ValueError` if the step vanishes.
pub fn nonlin_solve(
    mut f: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    method: NonlinMethod,
    opts: &NonlinOptions,
) -> Result<Vec<f64>> {
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    let mut fx_norm = norm2(&fx);
    let alpha = opts.alpha.unwrap_or_else(|| {
        let nf = norm2(&fx);
        if nf == 0.0 {
            1.0
        } else {
            0.5 * norm2(x0).max(1.0) / nf
        }
    });
    let identity_scaled = |s: f64| -> Dense {
        (0..n)
            .map(|i| (0..n).map(|j| if i == j { s } else { 0.0 }).collect())
            .collect()
    };
    let setup = |alpha: f64| -> State {
        match method {
            NonlinMethod::Broyden1 | NonlinMethod::Broyden2 => State::Gm(identity_scaled(-alpha)),
            NonlinMethod::Anderson { .. } => State::Anderson {
                dx: Vec::new(),
                df: Vec::new(),
                a: Vec::new(),
            },
            NonlinMethod::DiagBroyden => State::Diag(vec![1.0 / alpha; n]),
            NonlinMethod::LinearMixing => State::Linear,
            NonlinMethod::ExcitingMixing { .. } => State::Exciting(vec![alpha; n]),
        }
    };
    let mut state = setup(alpha);
    let (mut last_x, mut last_f) = (x.clone(), fx.clone());
    let maxiter = opts.maxiter.unwrap_or(100 * (n + 1));
    let (mut dx, mut f0_norm) = (vec![f64::INFINITY; n], None::<f64>);
    for _ in 0..maxiter {
        // the termination test
        let (f_norm, x_norm, dx_norm) = (maxnorm(&fx), maxnorm(&x), maxnorm(&dx));
        let f0 = *f0_norm.get_or_insert(f_norm);
        if f_norm == 0.0
            || (f_norm <= opts.f_tol
                && f_norm / opts.f_rtol <= f0
                && dx_norm <= opts.x_tol
                && dx_norm / opts.x_rtol <= x_norm)
        {
            return Ok(x);
        }
        // the step: dx = -J^{-1} F
        let mut step = match &mut state {
            State::Gm(gm) => {
                let r = matvec(gm, &fx);
                if r.iter().all(|v| v.is_finite()) {
                    r
                } else {
                    state = setup(alpha);
                    match &state {
                        State::Gm(g) => matvec(g, &fx),
                        _ => unreachable!(),
                    }
                }
            }
            State::Anderson {
                dx: dxs,
                df: dfs,
                a,
            } => {
                let mut d: Vec<f64> = fx.iter().map(|v| -alpha * v).collect();
                if !dxs.is_empty() {
                    let rhs: Vec<f64> = dfs.iter().map(|g| dot(g, &fx)).collect();
                    if let Some(gamma) = solve_dense(a, &rhs) {
                        for (m, g) in gamma.iter().enumerate() {
                            for i in 0..n {
                                d[i] += g * (dxs[m][i] + alpha * dfs[m][i]);
                            }
                        }
                    } else {
                        dxs.clear();
                        dfs.clear();
                    }
                }
                d
            }
            State::Diag(d) => fx.iter().zip(d.iter()).map(|(v, di)| -v / di).collect(),
            State::Linear => fx.iter().map(|v| -v * alpha).collect(),
            State::Exciting(beta) => fx.iter().zip(beta.iter()).map(|(v, b)| -v * b).collect(),
        };
        step.iter_mut().for_each(|v| *v = -*v);
        dx = step;
        if norm2(&dx) == 0.0 {
            return Err(NumError::new(
                ErrorKind::Value,
                "Jacobian inversion yielded zero vector. This indicates a bug in the Jacobian approximation.",
            ));
        }
        // the line search
        if opts.line_search {
            let phi0 = fx_norm * fx_norm;
            let mut cache: (f64, f64, Vec<f64>) = (0.0, phi0, fx.clone());
            let mut phi = |s: f64| -> f64 {
                if s == cache.0 {
                    return cache.1;
                }
                let xt: Vec<f64> = x.iter().zip(&dx).map(|(a, b)| a + s * b).collect();
                let v = f(&xt);
                let nv = if v.iter().all(|t| t.is_finite()) {
                    norm2(&v)
                } else {
                    f64::INFINITY
                };
                cache = (s, nv * nv, v);
                cache.1
            };
            let found = scalar_search_armijo(&mut phi, phi0, -phi0, 1e-4, 1.0, 1e-2);
            let s = found.unwrap_or(1.0);
            for (xi, di) in x.iter_mut().zip(&dx) {
                *xi += s * di;
            }
            fx = if s == cache.0 { cache.2 } else { f(&x) };
        } else {
            for (xi, di) in x.iter_mut().zip(&dx) {
                *xi += di;
            }
            fx = f(&x);
        }
        fx_norm = norm2(&fx);
        // the Jacobian update
        let df: Vec<f64> = fx.iter().zip(&last_f).map(|(a, b)| a - b).collect();
        let ddx: Vec<f64> = x.iter().zip(&last_x).map(|(a, b)| a - b).collect();
        let (dx_n, df_n) = (norm2(&ddx), norm2(&df));
        match (&mut state, method) {
            (State::Gm(gm), NonlinMethod::Broyden1) => {
                let v = rmatvec(gm, &ddx);
                let gdf = matvec(gm, &df);
                let c: Vec<f64> = ddx.iter().zip(&gdf).map(|(a, b)| a - b).collect();
                let denom = dot(&df, &v);
                for (i, row) in gm.iter_mut().enumerate() {
                    for (j, e) in row.iter_mut().enumerate() {
                        *e += c[i] * v[j] / denom;
                    }
                }
            }
            (State::Gm(gm), NonlinMethod::Broyden2) => {
                let gdf = matvec(gm, &df);
                let c: Vec<f64> = ddx.iter().zip(&gdf).map(|(a, b)| a - b).collect();
                for (i, row) in gm.iter_mut().enumerate() {
                    for (j, e) in row.iter_mut().enumerate() {
                        *e += c[i] * df[j] / (df_n * df_n);
                    }
                }
            }
            (
                State::Anderson {
                    dx: dxs,
                    df: dfs,
                    a,
                },
                NonlinMethod::Anderson { m, w0 },
            ) if m > 0 => {
                dxs.push(ddx);
                dfs.push(df);
                while dxs.len() > m {
                    dxs.remove(0);
                    dfs.remove(0);
                }
                let k = dxs.len();
                *a = vec![vec![0.0; k]; k];
                for i in 0..k {
                    for j in i..k {
                        let wd = if i == j { w0 * w0 } else { 0.0 };
                        let v = (1.0 + wd) * dot(&dfs[i], &dfs[j]);
                        a[i][j] = v;
                        a[j][i] = v;
                    }
                }
            }
            (State::Diag(d), NonlinMethod::DiagBroyden) => {
                for i in 0..n {
                    d[i] -= (df[i] + d[i] * ddx[i]) * ddx[i] / (dx_n * dx_n);
                }
            }
            (State::Exciting(beta), NonlinMethod::ExcitingMixing { alphamax }) => {
                for i in 0..n {
                    if fx[i] * last_f[i] > 0.0 {
                        beta[i] += alpha;
                    } else {
                        beta[i] = alpha;
                    }
                    beta[i] = beta[i].clamp(0.0, alphamax);
                }
            }
            _ => {}
        }
        last_x.clone_from(&x);
        last_f.clone_from(&fx);
    }
    Err(runtime(format!(
        "nonlin_solve did not converge in {maxiter} iterations"
    )))
}

macro_rules! solver {
    ($(#[$m:meta])* $name:ident, $method:expr) => {
        $(#[$m])*
        ///
        /// # Errors
        /// As [`nonlin_solve`].
        pub fn $name(f: impl FnMut(&[f64]) -> Vec<f64>, xin: &[f64], opts: &NonlinOptions) -> Result<Vec<f64>> {
            nonlin_solve(f, xin, $method, opts)
        }
    };
}

solver!(
    /// `scipy.optimize.broyden1(F, xin)`.
    broyden1,
    NonlinMethod::Broyden1
);
solver!(
    /// `scipy.optimize.broyden2(F, xin)`.
    broyden2,
    NonlinMethod::Broyden2
);
solver!(
    /// `scipy.optimize.diagbroyden(F, xin)`.
    diagbroyden,
    NonlinMethod::DiagBroyden
);
solver!(
    /// `scipy.optimize.linearmixing(F, xin)`.
    linearmixing,
    NonlinMethod::LinearMixing
);

/// `scipy.optimize.anderson(F, xin, M, w0)`.
///
/// # Errors
/// As [`nonlin_solve`].
pub fn anderson(
    f: impl FnMut(&[f64]) -> Vec<f64>,
    xin: &[f64],
    m: usize,
    w0: f64,
    opts: &NonlinOptions,
) -> Result<Vec<f64>> {
    nonlin_solve(f, xin, NonlinMethod::Anderson { m, w0 }, opts)
}

/// `scipy.optimize.excitingmixing(F, xin, alphamax)`.
///
/// # Errors
/// As [`nonlin_solve`].
pub fn excitingmixing(
    f: impl FnMut(&[f64]) -> Vec<f64>,
    xin: &[f64],
    alphamax: f64,
    opts: &NonlinOptions,
) -> Result<Vec<f64>> {
    nonlin_solve(f, xin, NonlinMethod::ExcitingMixing { alphamax }, opts)
}

/// `scipy.optimize.newton_krylov(F, xin)`: Newton's method for `F(x) = 0` with Jacobian-vector products from finite differences
/// (SciPy solves the Newton systems with LGMRES; the port forms the finite-difference Jacobian and solves directly, so both reach
/// the same root, to the tolerance `f_tol`).
///
/// # Errors
/// `RuntimeError` (`NoConvergence`) if `maxiter` is reached.
pub fn newton_krylov(
    mut f: impl FnMut(&[f64]) -> Vec<f64>,
    xin: &[f64],
    opts: &NonlinOptions,
) -> Result<Vec<f64>> {
    let n = xin.len();
    let maxiter = opts.maxiter.unwrap_or(100 * (n + 1));
    let mut x = xin.to_vec();
    let mut fx = f(&x);
    let f0 = fx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let max_abs = |v: &[f64]| v.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
    let rdiff = f64::EPSILON.sqrt();
    for _ in 0..maxiter {
        let fn_max = max_abs(&fx);
        if fn_max <= opts.f_tol && fn_max <= opts.f_rtol * f0 {
            return Ok(x);
        }
        // finite-difference Jacobian, column by column
        let mut jac = vec![0.0; n * n];
        for j in 0..n {
            let h = rdiff * x[j].abs().max(1.0);
            let mut xp = x.clone();
            xp[j] += h;
            let fp = f(&xp);
            for i in 0..n {
                jac[i * n + j] = (fp[i] - fx[i]) / h;
            }
        }
        let rhs: Vec<f64> = fx.iter().map(|v| -v).collect();
        let dx = crate::linalg::solve(
            &num_rs::ndarray::NdArray::from_vec(jac, &[n, n])?,
            &num_rs::ndarray::NdArray::from_values(rhs),
            crate::linalg::AssumeA::General,
            false,
            false,
        )
        .map_err(|_| runtime("the Jacobian is singular"))?
        .to_vec();
        // halve the step until the residual decreases
        let mut t = 1.0;
        let norm0 = norm2(&fx);
        let (mut xn, mut fnew) = (x.clone(), fx.clone());
        for _ in 0..40 {
            xn = x.iter().zip(&dx).map(|(a, d)| a + t * d).collect();
            fnew = f(&xn);
            if norm2(&fnew) < norm0 || t < 1e-8 {
                break;
            }
            t *= 0.5;
        }
        x = xn;
        fx = fnew;
    }
    Err(runtime("no convergence"))
}
