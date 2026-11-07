//! Nonlinear least squares (`leastsq`, `least_squares`, `curve_fit`), root finding for systems (`fsolve`, `root`), `nnls`,
//! `lsq_linear`.
//!
//! The minimisers are Levenberg-Marquardt iterations run to tight tolerances, so the solutions agree with SciPy's (MINPACK) to the
//! accuracy of SciPy's own stopping rules; the iteration counts do not.

use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Solves `a x = b` by Gaussian elimination with partial pivoting; `None` if singular.
pub(super) fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col] == 0.0 || !a[piv][col].is_finite() {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..n {
            let f = a[r][col] / a[col][col];
            if f != 0.0 {
                let pivot_row = a[col].clone();
                for (target, v) in a[r][col..].iter_mut().zip(&pivot_row[col..]) {
                    *target -= f * v;
                }
                let bv = b[col];
                b[r] -= f * bv;
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|c| a[r][c] * x[c]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// A residual function.
pub type Residual<'a> = &'a mut dyn FnMut(&[f64]) -> Vec<f64>;
/// An analytic Jacobian: rows are residuals, columns are variables.
pub type JacobianFn<'a> = Option<&'a mut dyn FnMut(&[f64]) -> Vec<Vec<f64>>>;

fn fd_jacobian(f: Residual<'_>, x: &[f64], f0: &[f64], nfev: &mut usize) -> Vec<Vec<f64>> {
    let m = f0.len();
    let n = x.len();
    let rel = f64::EPSILON.sqrt();
    let mut jac = vec![vec![0.0; n]; m];
    for j in 0..n {
        let sign = if x[j] >= 0.0 { 1.0 } else { -1.0 };
        let h = rel * sign * x[j].abs().max(1.0);
        let mut xh = x.to_vec();
        xh[j] = x[j] + h;
        let dx = xh[j] - x[j];
        let fh = f(&xh);
        *nfev += 1;
        for i in 0..m {
            jac[i][j] = (fh[i] - f0[i]) / dx;
        }
    }
    jac
}

/// The options of the least-squares routines.
#[derive(Clone, Debug)]
pub struct LsqOptions {
    /// Tolerance on the relative reduction of the cost (`1e-14`).
    pub ftol: f64,
    /// Tolerance on the step relative to `x` (`1e-14`).
    pub xtol: f64,
    /// Tolerance on the (projected) gradient (`1e-12`).
    pub gtol: f64,
    /// Largest number of evaluations of the residuals (`2000 N`).
    pub max_nfev: Option<usize>,
    /// Bounds `(lower, upper)` on the variables.
    pub bounds: Option<(Vec<f64>, Vec<f64>)>,
}

impl Default for LsqOptions {
    fn default() -> Self {
        Self {
            ftol: 1e-14,
            xtol: 1e-14,
            gtol: 1e-12,
            max_nfev: None,
            bounds: None,
        }
    }
}

/// The result of a least-squares fit.
#[derive(Clone, Debug)]
pub struct LsqResult {
    /// The solution.
    pub x: Vec<f64>,
    /// Half the sum of squares of the residuals at the solution.
    pub cost: f64,
    /// The residuals.
    pub fun: Vec<f64>,
    /// The Jacobian at the solution.
    pub jac: Vec<Vec<f64>>,
    /// Evaluations of the residuals.
    pub nfev: usize,
    /// 1 if a tolerance was met, 0 if the limit on evaluations was reached.
    pub status: i32,
    /// Whether a tolerance was met.
    pub success: bool,
}

fn clip(x: &[f64], b: &Option<(Vec<f64>, Vec<f64>)>) -> Vec<f64> {
    match b {
        None => x.to_vec(),
        Some((lb, ub)) => x
            .iter()
            .enumerate()
            .map(|(i, v)| v.max(lb[i]).min(ub[i]))
            .collect(),
    }
}

/// `scipy.optimize.least_squares(fun, x0, jac, bounds, method='lm' / 'trf')` by a (projected) Levenberg-Marquardt iteration.
///
/// # Errors
/// `ValueError` if the bounds are reversed or `x0` is outside them.
pub fn least_squares(
    mut fun: impl FnMut(&[f64]) -> Vec<f64>,
    mut jac: JacobianFn<'_>,
    x0: &[f64],
    options: &LsqOptions,
) -> Result<LsqResult> {
    let n = x0.len();
    if let Some((lb, ub)) = &options.bounds {
        if lb.iter().zip(ub).any(|(l, u)| l >= u) {
            return Err(value_error(
                "Each lower bound must be strictly less than each upper bound.",
            ));
        }
        if x0.iter().enumerate().any(|(i, v)| *v < lb[i] || *v > ub[i]) {
            return Err(value_error("`x0` is infeasible."));
        }
    }
    let max_nfev = options.max_nfev.unwrap_or(2000 * n.max(1));
    let mut nfev = 0usize;
    let mut x = x0.to_vec();
    let mut r = fun(&x);
    nfev += 1;
    let mut cost = 0.5 * dot(&r, &r);
    let eval_jac = |fun: Residual<'_>,
                    jac: &mut JacobianFn<'_>,
                    x: &[f64],
                    r: &[f64],
                    nfev: &mut usize|
     -> Vec<Vec<f64>> {
        match jac.as_mut() {
            Some(j) => j(x),
            None => fd_jacobian(fun, x, r, nfev),
        }
    };
    let mut j = eval_jac(&mut fun, &mut jac, &x, &r, &mut nfev);
    let mut mu = 0.0;
    let mut nu = 2.0;
    let mut first = true;
    let mut status = 0;
    'outer: while nfev < max_nfev {
        // J'J and J'r on the free variables
        let g_full: Vec<f64> = (0..n)
            .map(|k| (0..r.len()).map(|i| j[i][k] * r[i]).sum())
            .collect();
        let free: Vec<usize> = (0..n)
            .filter(|&k| match &options.bounds {
                None => true,
                Some((lb, ub)) => {
                    !((x[k] <= lb[k] && g_full[k] > 0.0) || (x[k] >= ub[k] && g_full[k] < 0.0))
                }
            })
            .collect();
        let gmax = free.iter().map(|&k| g_full[k].abs()).fold(0.0, f64::max);
        if gmax <= options.gtol || free.is_empty() {
            status = 1;
            break;
        }
        let jtj: Vec<Vec<f64>> = free
            .iter()
            .map(|&a| {
                free.iter()
                    .map(|&b| (0..r.len()).map(|i| j[i][a] * j[i][b]).sum())
                    .collect()
            })
            .collect();
        if first {
            mu = 1e-3
                * (0..free.len())
                    .map(|k| jtj[k][k])
                    .fold(0.0, f64::max)
                    .max(1e-12);
            first = false;
        }
        loop {
            if nfev >= max_nfev {
                break 'outer;
            }
            let mut a = jtj.clone();
            for k in 0..free.len() {
                let d = jtj[k][k].max(1e-12);
                a[k][k] += mu * d;
            }
            let rhs: Vec<f64> = free.iter().map(|&k| -g_full[k]).collect();
            let Some(h) = solve_dense(a, rhs) else {
                mu = (mu * nu).max(1e-12);
                nu *= 2.0;
                if mu > 1e30 {
                    break 'outer;
                }
                continue;
            };
            let mut xn = x.clone();
            for (idx, &k) in free.iter().enumerate() {
                xn[k] += h[idx];
            }
            let xn = clip(&xn, &options.bounds);
            let step: Vec<f64> = (0..n).map(|k| xn[k] - x[k]).collect();
            let rn = fun(&xn);
            nfev += 1;
            let cost_new = 0.5 * dot(&rn, &rn);
            // predicted reduction for the actual (possibly clipped) step
            let jstep: Vec<f64> = (0..r.len())
                .map(|i| (0..n).map(|k| j[i][k] * step[k]).sum())
                .collect();
            let predicted = -(dot(&jstep, &r)) - 0.5 * dot(&jstep, &jstep);
            let actual = cost - cost_new;
            let rho = if predicted > 0.0 {
                actual / predicted
            } else {
                -1.0
            };
            if cost_new.is_finite() && actual > 0.0 {
                let small_step = norm(&step) <= options.xtol * (norm(&x) + options.xtol);
                let small_cost = actual <= options.ftol * cost;
                x = xn;
                r = rn;
                cost = cost_new;
                j = eval_jac(&mut fun, &mut jac, &x, &r, &mut nfev);
                mu *= (1.0 / 3.0_f64).max(1.0 - (2.0 * rho - 1.0).powi(3));
                nu = 2.0;
                if cost == 0.0 || small_step || small_cost && rho > 0.0 {
                    status = 1;
                    break 'outer;
                }
                break;
            }
            let small_step = norm(&step) <= options.xtol * (norm(&x) + options.xtol);
            if small_step {
                status = 1;
                break 'outer;
            }
            mu *= nu;
            nu *= 2.0;
            if mu > 1e30 {
                status = 1;
                break 'outer;
            }
        }
    }
    Ok(LsqResult {
        x,
        cost,
        fun: r,
        jac: j,
        nfev,
        status,
        success: status > 0,
    })
}

/// `scipy.optimize.leastsq(func, x0)`: the minimiser of the sum of squares of `func`.
///
/// # Errors
/// As [`least_squares`].
pub fn leastsq(
    func: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    jac: JacobianFn<'_>,
) -> Result<LsqResult> {
    least_squares(func, jac, x0, &LsqOptions::default())
}

/// The result of [`curve_fit`].
#[derive(Clone, Debug)]
pub struct CurveFit {
    /// The optimal parameters.
    pub popt: Vec<f64>,
    /// The estimated covariance of `popt`.
    pub pcov: Vec<Vec<f64>>,
}

/// `scipy.optimize.curve_fit(f, xdata, ydata, p0, sigma, absolute_sigma)`: `f(xdata, params)` gives the model for every `x`.
///
/// # Errors
/// `ValueError` for data of different lengths, or fewer data than parameters.
pub fn curve_fit(
    mut f: impl FnMut(&[f64], &[f64]) -> Vec<f64>,
    xdata: &[f64],
    ydata: &[f64],
    p0: &[f64],
    sigma: Option<&[f64]>,
    absolute_sigma: bool,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
) -> Result<CurveFit> {
    if xdata.len() != ydata.len() {
        return Err(value_error(
            "`xdata` and `ydata` must have the same length.",
        ));
    }
    if ydata.len() < p0.len() {
        return Err(NumError::new(
            ErrorKind::Type,
            "The number of func parameters=".to_string()
                + &p0.len().to_string()
                + " must not exceed the number of data points="
                + &ydata.len().to_string(),
        ));
    }
    let weights: Vec<f64> = match sigma {
        Some(s) => s.iter().map(|v| 1.0 / v).collect(),
        None => vec![1.0; ydata.len()],
    };
    let resid = |p: &[f64]| -> Vec<f64> {
        let model = f(xdata, p);
        model
            .iter()
            .zip(ydata)
            .zip(&weights)
            .map(|((m, y), w)| (m - y) * w)
            .collect()
    };
    let opts = LsqOptions {
        bounds,
        ..LsqOptions::default()
    };
    let res = least_squares(resid, None, p0, &opts)?;
    let (m, n) = (ydata.len(), p0.len());
    // pcov = (J'J)^+ via the SVD of the Jacobian, as SciPy does
    let flat: Vec<f64> = res.jac.iter().flatten().copied().collect();
    let jac = NdArray::from_vec(flat, &[m, n])?;
    let svd = crate::linalg::svd(&jac, false, true)?;
    let s = svd.s.to_vec();
    let vh = svd
        .vh
        .ok_or_else(|| NumError::new(ErrorKind::LinAlg, "no vh"))?
        .to_vec();
    let threshold = f64::EPSILON * m.max(n) as f64 * s.first().copied().unwrap_or(0.0);
    let keep = s.iter().filter(|v| **v > threshold).count();
    let mut pcov = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            pcov[a][b] = (0..keep)
                .map(|k| vh[k * n + a] * vh[k * n + b] / (s[k] * s[k]))
                .sum();
        }
    }
    if m > n {
        let s_sq = 2.0 * res.cost / (m - n) as f64;
        if !absolute_sigma {
            pcov.iter_mut().flatten().for_each(|v| *v *= s_sq);
        }
    } else if !absolute_sigma {
        pcov.iter_mut().flatten().for_each(|v| *v = f64::INFINITY);
    }
    Ok(CurveFit { popt: res.x, pcov })
}

/// The result of [`fsolve`] and [`root`].
#[derive(Clone, Debug)]
pub struct RootResult {
    /// The solution.
    pub x: Vec<f64>,
    /// The function at the solution.
    pub fun: Vec<f64>,
    /// Evaluations of the function.
    pub nfev: usize,
    /// Whether a root was found.
    pub success: bool,
}

/// `scipy.optimize.root(fun, x0, jac, method='hybr')` / `fsolve`: a root of a system of equations (as many equations as unknowns).
///
/// # Errors
/// `TypeError` if the system is not square.
pub fn fsolve(
    mut func: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    jac: JacobianFn<'_>,
    xtol: f64,
) -> Result<RootResult> {
    let f0 = func(x0);
    if f0.len() < x0.len() {
        return Err(NumError::new(
            ErrorKind::Type,
            format!(
                "fsolve: there is a mismatch between the input and output shape of the 'func' argument: {} equations for {} unknowns.",
                f0.len(),
                x0.len()
            ),
        ));
    }
    let opts = LsqOptions {
        xtol: xtol.min(1e-12),
        ftol: 1e-30,
        gtol: 1e-14,
        ..LsqOptions::default()
    };
    let res = least_squares(&mut func, jac, x0, &opts)?;
    let scale = norm(&res.fun);
    let success = scale <= 1e-6 * (1.0 + norm(&f0)) && res.status > 0;
    Ok(RootResult {
        x: res.x,
        fun: res.fun,
        nfev: res.nfev,
        success,
    })
}

/// `scipy.optimize.nnls(A, b)`: `argmin ||A x - b||` subject to `x >= 0` (Lawson-Hanson). Returns the solution and the residual norm.
///
/// # Errors
/// `ValueError` for a `b` that does not match `A`.
pub fn nnls(a: &[Vec<f64>], b: &[f64]) -> Result<(Vec<f64>, f64)> {
    let m = a.len();
    let n = a.first().map_or(0, Vec::len);
    if b.len() != m {
        return Err(value_error(format!(
            "Incompatible dimensions. The first dimension of A is {m}, while the shape of b is ({},)",
            b.len()
        )));
    }
    let tol = 10.0
        * f64::EPSILON
        * m.max(n) as f64
        * a.iter().flatten().fold(0.0_f64, |s, v| s.max(v.abs()));
    let mut x = vec![0.0; n];
    let mut passive = vec![false; n];
    let maxiter = 3 * n.max(1);
    let mut iter = 0usize;
    let residual = |x: &[f64]| -> Vec<f64> { (0..m).map(|i| b[i] - dot(&a[i], x)).collect() };
    loop {
        let r = residual(&x);
        let w: Vec<f64> = (0..n)
            .map(|j| (0..m).map(|i| a[i][j] * r[i]).sum())
            .collect();
        let cand = (0..n)
            .filter(|&j| !passive[j])
            .max_by(|&p, &q| w[p].partial_cmp(&w[q]).unwrap_or(std::cmp::Ordering::Equal));
        let Some(t) = cand else { break };
        if w[t] <= tol {
            break;
        }
        passive[t] = true;
        loop {
            iter += 1;
            let p_idx: Vec<usize> = (0..n).filter(|&j| passive[j]).collect();
            let s = lsq_subset(a, b, &p_idx, n);
            if p_idx.iter().all(|&j| s[j] > 0.0) {
                x = s;
                break;
            }
            let alpha = p_idx
                .iter()
                .filter(|&&j| s[j] <= 0.0)
                .map(|&j| x[j] / (x[j] - s[j]))
                .fold(f64::INFINITY, f64::min);
            for j in 0..n {
                x[j] += alpha * (s[j] - x[j]);
            }
            for j in 0..n {
                if passive[j] && x[j].abs() < tol {
                    passive[j] = false;
                    x[j] = 0.0;
                }
            }
            if iter > maxiter * 10 {
                break;
            }
        }
        if iter > maxiter * 10 {
            break;
        }
    }
    let r = residual(&x);
    Ok((x, norm(&r)))
}

/// Least squares on the columns in `idx` (zero elsewhere), by the normal equations refined once.
fn lsq_subset(a: &[Vec<f64>], b: &[f64], idx: &[usize], n: usize) -> Vec<f64> {
    let m = a.len();
    let k = idx.len();
    let ata: Vec<Vec<f64>> = (0..k)
        .map(|p| {
            (0..k)
                .map(|q| (0..m).map(|i| a[i][idx[p]] * a[i][idx[q]]).sum())
                .collect()
        })
        .collect();
    let atb: Vec<f64> = (0..k)
        .map(|p| (0..m).map(|i| a[i][idx[p]] * b[i]).sum())
        .collect();
    let mut z = solve_dense(ata.clone(), atb.clone()).unwrap_or_else(|| vec![0.0; k]);
    // one step of iterative refinement
    let res: Vec<f64> = (0..k)
        .map(|p| atb[p] - (0..k).map(|q| ata[p][q] * z[q]).sum::<f64>())
        .collect();
    if let Some(dz) = solve_dense(ata, res) {
        for (zv, d) in z.iter_mut().zip(dz) {
            *zv += d;
        }
    }
    let mut out = vec![0.0; n];
    for (p, &j) in idx.iter().enumerate() {
        out[j] = z[p];
    }
    out
}

/// The result of [`lsq_linear`].
#[derive(Clone, Debug)]
pub struct LsqLinear {
    /// The solution.
    pub x: Vec<f64>,
    /// Half the sum of squared residuals.
    pub cost: f64,
    /// The residuals `A x - b`.
    pub fun: Vec<f64>,
}

/// `scipy.optimize.lsq_linear(A, b, bounds)`: linear least squares with bounds on the variables.
///
/// # Errors
/// `ValueError` for reversed bounds or a `b` that does not match `A`.
pub fn lsq_linear(
    a: &[Vec<f64>],
    b: &[f64],
    bounds: Option<(Vec<f64>, Vec<f64>)>,
) -> Result<LsqLinear> {
    let n = a.first().map_or(0, Vec::len);
    if b.len() != a.len() {
        return Err(value_error(
            "`b` must have as many entries as `A` has rows.",
        ));
    }
    let resid =
        move |x: &[f64]| -> Vec<f64> { (0..a.len()).map(|i| dot(&a[i], x) - b[i]).collect() };
    // SciPy first takes the unconstrained least-squares solution (`lstsq` with `rcond=-1`, LAPACK's machine precision) and returns it
    // if it lies within the bounds, which it always does without bounds
    if n > 0 && !a.is_empty() {
        let flat: Vec<f64> = a.iter().flatten().copied().collect();
        if let Ok(am) = NdArray::from_vec(flat, &[a.len(), n])
            && let Ok(sol) =
                num_rs::linalg::lstsq(&am, &NdArray::from_values(b.to_vec()), Some(-1.0))
        {
            let x = sol.solution.to_vec();
            let inside = bounds.as_ref().is_none_or(|(lb, ub)| {
                x.iter()
                    .enumerate()
                    .all(|(i, v)| *v >= lb[i] && *v <= ub[i])
            });
            if inside {
                let fun = resid(&x);
                let cost = 0.5 * dot(&fun, &fun);
                return Ok(LsqLinear { x, cost, fun });
            }
        }
    }
    let x0: Vec<f64> = match &bounds {
        None => vec![0.0; n],
        Some((lb, ub)) => (0..n).map(|i| 0.0_f64.max(lb[i]).min(ub[i])).collect(),
    };
    let opts = LsqOptions {
        bounds,
        ..LsqOptions::default()
    };
    let mut jac = |_x: &[f64]| -> Vec<Vec<f64>> { a.to_vec() };
    let res = least_squares(resid, Some(&mut jac), &x0, &opts)?;
    Ok(LsqLinear {
        x: res.x,
        cost: res.cost,
        fun: res.fun,
    })
}
