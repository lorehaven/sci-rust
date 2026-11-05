//! `scipy.integrate.solve_bvp`: the collocation solver for boundary value problems (`scipy/integrate/_bvp.py`) for real
//! systems, with unknown parameters and singular terms. Jacobians of `fun` and `bc` are estimated by forward
//! differences, and the collocation system is solved with a dense LU factorisation instead of SuperLU.

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use crate::linalg::pinv;
use crate::{ErrorKind, NumError, Result};

const EPS: f64 = f64::EPSILON;

/// A matrix as rows (`y` is `n` rows by `m` mesh points).
pub type Mat = Vec<Vec<f64>>;

/// The right-hand side `f(x, y, p)`: `x` holds the `m` mesh points, `y` is `n` by `m`, the result is `n` by `m`.
pub type BvpFun<'a> = &'a dyn Fn(&[f64], &Mat, &[f64]) -> Mat;
/// The boundary conditions `bc(ya, yb, p)`, `n + k` residuals.
pub type BvpBc<'a> = &'a dyn Fn(&[f64], &[f64], &[f64]) -> Vec<f64>;

/// The options of [`solve_bvp`].
#[derive(Clone, Debug)]
pub struct BvpOptions {
    /// The relative tolerance of the residuals (`1e-3`).
    pub tol: f64,
    /// The largest number of mesh nodes (`1000`).
    pub max_nodes: usize,
    /// The tolerance of the boundary conditions (`tol` if `None`).
    pub bc_tol: Option<f64>,
}

impl Default for BvpOptions {
    fn default() -> Self {
        Self {
            tol: 1e-3,
            max_nodes: 1000,
            bc_tol: None,
        }
    }
}

/// The cubic spline solution (`PPoly`, one cubic per mesh interval and component).
#[derive(Clone, Debug, PartialEq)]
pub struct BvpSolution {
    x: Vec<f64>,
    /// `c[j][i][q]`: the coefficient of `(x - x_q)^(3 - j)` of component `i` on interval `q`.
    c: Vec<Mat>,
}

impl BvpSolution {
    /// The `deriv`-th derivative of every component at `x` (extrapolating outside the mesh).
    #[must_use]
    pub fn eval(&self, x: f64, deriv: usize) -> Vec<f64> {
        let m1 = self.x.len() - 1;
        let q = self
            .x
            .partition_point(|&v| v <= x)
            .saturating_sub(1)
            .min(m1 - 1);
        let dx = x - self.x[q];
        let n = self.c[0].len();
        (0..n)
            .map(|i| {
                // coefficients in decreasing powers: c0 dx^3 + c1 dx^2 + c2 dx + c3
                let mut co = [
                    self.c[0][i][q],
                    self.c[1][i][q],
                    self.c[2][i][q],
                    self.c[3][i][q],
                ];
                let mut deg = 3;
                for _ in 0..deriv {
                    if deg == 0 {
                        return 0.0;
                    }
                    for (j, c) in co.iter_mut().enumerate().take(deg) {
                        *c *= (deg - j) as f64;
                    }
                    deg -= 1;
                }
                (0..=deg).fold(0.0, |acc, j| acc * dx + co[j])
            })
            .collect()
    }

    fn eval_mesh(&self, xs: &[f64], deriv: usize) -> Mat {
        let n = self.c[0].len();
        let mut out = vec![vec![0.0; xs.len()]; n];
        for (j, &x) in xs.iter().enumerate() {
            for (i, v) in self.eval(x, deriv).into_iter().enumerate() {
                out[i][j] = v;
            }
        }
        out
    }
}

/// What [`solve_bvp`] returns.
#[derive(Clone, Debug)]
pub struct BvpResult {
    /// The cubic spline solution.
    pub sol: BvpSolution,
    /// The found parameters.
    pub p: Option<Vec<f64>>,
    /// The final mesh.
    pub x: Vec<f64>,
    /// The solution at the mesh (`n` by `m`).
    pub y: Mat,
    /// The derivative at the mesh.
    pub yp: Mat,
    /// The relative residual on every interval.
    pub rms_residuals: Vec<f64>,
    /// The number of iterations.
    pub niter: usize,
    /// 0: converged; 1: too many nodes; 2: singular Jacobian; 3: boundary conditions not satisfied.
    pub status: i32,
    /// Describes the status.
    pub message: String,
    /// Whether the solver converged.
    pub success: bool,
}

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

fn zeros(r: usize, c: usize) -> Mat {
    vec![vec![0.0; c]; r]
}

fn matvec(a: &Mat, v: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|r| r.iter().zip(v).map(|(x, y)| x * y).sum())
        .collect()
}

/// Forward-difference Jacobians of `fun` with respect to `y` (`[i][j][q]`) and `p` (`[i][c][q]`).
fn estimate_fun_jac(
    fun: BvpFun<'_>,
    x: &[f64],
    y: &Mat,
    p: &[f64],
    f0: &Mat,
) -> (Vec<Mat>, Vec<Mat>) {
    let (n, m) = (y.len(), x.len());
    let mut df_dy = vec![zeros(n, m); n];
    for i in 0..n {
        let mut y_new = y.clone();
        let mut hi = vec![0.0; m];
        for q in 0..m {
            let h = EPS.sqrt() * (1.0 + y[i][q].abs());
            y_new[i][q] += h;
            hi[q] = y_new[i][q] - y[i][q];
        }
        let f_new = fun(x, &y_new, p);
        for r in 0..n {
            for q in 0..m {
                df_dy[r][i][q] = (f_new[r][q] - f0[r][q]) / hi[q];
            }
        }
    }
    let k = p.len();
    let mut df_dp = vec![zeros(k, m); n];
    for c in 0..k {
        let mut p_new = p.to_vec();
        p_new[c] += EPS.sqrt() * (1.0 + p[c].abs());
        let hi = p_new[c] - p[c];
        let f_new = fun(x, y, &p_new);
        for r in 0..n {
            for q in 0..m {
                df_dp[r][c][q] = (f_new[r][q] - f0[r][q]) / hi;
            }
        }
    }
    (df_dy, df_dp)
}

/// Jacobians of the boundary conditions: `(n + k) x n` for `ya` and `yb`, `(n + k) x k` for `p`.
fn estimate_bc_jac(
    bc: BvpBc<'_>,
    ya: &[f64],
    yb: &[f64],
    p: &[f64],
    bc0: &[f64],
) -> (Mat, Mat, Mat) {
    let (n, k) = (ya.len(), p.len());
    let mut dya = zeros(n + k, n);
    let mut dyb = zeros(n + k, n);
    let mut dp = zeros(n + k, k);
    for i in 0..n {
        let mut a = ya.to_vec();
        a[i] += EPS.sqrt() * (1.0 + ya[i].abs());
        let hi = a[i] - ya[i];
        let r = bc(&a, yb, p);
        for row in 0..n + k {
            dya[row][i] = (r[row] - bc0[row]) / hi;
        }
        let mut b = yb.to_vec();
        b[i] += EPS.sqrt() * (1.0 + yb[i].abs());
        let hi = b[i] - yb[i];
        let r = bc(ya, &b, p);
        for row in 0..n + k {
            dyb[row][i] = (r[row] - bc0[row]) / hi;
        }
    }
    for c in 0..k {
        let mut pn = p.to_vec();
        pn[c] += EPS.sqrt() * (1.0 + p[c].abs());
        let hi = pn[c] - p[c];
        let r = bc(ya, yb, &pn);
        for row in 0..n + k {
            dp[row][c] = (r[row] - bc0[row]) / hi;
        }
    }
    (dya, dyb, dp)
}

struct Colloc {
    col_res: Mat,
    y_middle: Mat,
    f: Mat,
    f_middle: Mat,
}

fn collocation_fun(fun: BvpFun<'_>, y: &Mat, p: &[f64], x: &[f64], h: &[f64]) -> Colloc {
    let (n, m) = (y.len(), x.len());
    let f = fun(x, y, p);
    let mut y_middle = zeros(n, m - 1);
    for i in 0..n {
        for q in 0..m - 1 {
            y_middle[i][q] = 0.5 * (y[i][q + 1] + y[i][q]) - 0.125 * h[q] * (f[i][q + 1] - f[i][q]);
        }
    }
    let x_mid: Vec<f64> = (0..m - 1).map(|q| x[q] + 0.5 * h[q]).collect();
    let f_middle = fun(&x_mid, &y_middle, p);
    let mut col_res = zeros(n, m - 1);
    for i in 0..n {
        for q in 0..m - 1 {
            col_res[i][q] =
                y[i][q + 1] - y[i][q] - h[q] / 6.0 * (f[i][q] + f[i][q + 1] + 4.0 * f_middle[i][q]);
        }
    }
    Colloc {
        col_res,
        y_middle,
        f,
        f_middle,
    }
}

/// Dense LU with partial pivoting; `None` when a pivot is exactly zero.
struct Lu {
    a: Mat,
    piv: Vec<usize>,
}

impl Lu {
    fn new(mut a: Mat) -> Option<Self> {
        let n = a.len();
        let mut piv = Vec::with_capacity(n);
        for c in 0..n {
            let (mut best, mut bv) = (c, a[c][c].abs());
            for r in c + 1..n {
                if a[r][c].abs() > bv {
                    best = r;
                    bv = a[r][c].abs();
                }
            }
            if bv == 0.0 || bv.is_nan() {
                return None;
            }
            a.swap(c, best);
            piv.push(best);
            for r in c + 1..n {
                let f = a[r][c] / a[c][c];
                a[r][c] = f;
                if f != 0.0 {
                    for j in c + 1..n {
                        let v = a[c][j];
                        a[r][j] -= f * v;
                    }
                }
            }
        }
        Some(Self { a, piv })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.a.len();
        let mut x = b.to_vec();
        for c in 0..n {
            x.swap(c, self.piv[c]);
        }
        for c in 0..n {
            for r in c + 1..n {
                let f = self.a[r][c];
                x[r] -= f * x[c];
            }
        }
        for r in (0..n).rev() {
            let mut s = x[r];
            for j in r + 1..n {
                s -= self.a[r][j] * x[j];
            }
            x[r] = s / self.a[r][r];
        }
        x
    }
}

#[allow(clippy::too_many_arguments)]
fn system_jac(
    fun: BvpFun<'_>,
    bc: BvpBc<'_>,
    x: &[f64],
    h: &[f64],
    y: &Mat,
    p: &[f64],
    cl: &Colloc,
    bc0: &[f64],
) -> Mat {
    let (n, m, k) = (y.len(), x.len(), p.len());
    let x_mid: Vec<f64> = (0..m - 1).map(|q| x[q] + 0.5 * h[q]).collect();
    let (df_dy, df_dp) = estimate_fun_jac(fun, x, y, p, &cl.f);
    let (df_dy_mid, mut df_dp_mid) = estimate_fun_jac(fun, &x_mid, &cl.y_middle, p, &cl.f_middle);
    let ya: Vec<f64> = y.iter().map(|r| r[0]).collect();
    let yb: Vec<f64> = y.iter().map(|r| r[m - 1]).collect();
    let (dbc_dya, dbc_dyb, dbc_dp) = estimate_bc_jac(bc, &ya, &yb, p, bc0);
    let size = m * n + k;
    let mut jac = zeros(size, size);
    for q in 0..m - 1 {
        let hq = h[q];
        // n x n blocks at this node and the next
        let a0 = |i: usize, j: usize| df_dy[i][j][q];
        let a1 = |i: usize, j: usize| df_dy[i][j][q + 1];
        let am = |i: usize, j: usize| df_dy_mid[i][j][q];
        for i in 0..n {
            for j in 0..n {
                let t0: f64 = (0..n).map(|l| am(i, l) * a0(l, j)).sum();
                let t1: f64 = (0..n).map(|l| am(i, l) * a1(l, j)).sum();
                let id = if i == j { 1.0 } else { 0.0 };
                jac[q * n + i][q * n + j] =
                    -id - hq / 6.0 * (a0(i, j) + 2.0 * am(i, j)) - hq * hq / 12.0 * t0;
                jac[q * n + i][(q + 1) * n + j] =
                    id - hq / 6.0 * (a1(i, j) + 2.0 * am(i, j)) + hq * hq / 12.0 * t1;
            }
        }
        for c in 0..k {
            for i in 0..n {
                let t: f64 = (0..n)
                    .map(|l| am(i, l) * (df_dp[l][c][q] - df_dp[l][c][q + 1]))
                    .sum();
                df_dp_mid[i][c][q] += 0.125 * hq * t;
                jac[q * n + i][m * n + c] =
                    -hq / 6.0 * (df_dp[i][c][q] + df_dp[i][c][q + 1] + 4.0 * df_dp_mid[i][c][q]);
            }
        }
    }
    for r in 0..n + k {
        let row = (m - 1) * n + r;
        for j in 0..n {
            jac[row][j] = dbc_dya[r][j];
            jac[row][(m - 1) * n + j] = dbc_dyb[r][j];
        }
        for c in 0..k {
            jac[row][m * n + c] = dbc_dp[r][c];
        }
    }
    jac
}

fn residual_vector(cl: &Colloc, bc_res: &[f64]) -> Vec<f64> {
    let (n, m1) = (cl.col_res.len(), cl.col_res[0].len());
    let mut res = Vec::with_capacity(n * m1 + bc_res.len());
    for q in 0..m1 {
        for i in 0..n {
            res.push(cl.col_res[i][q]);
        }
    }
    res.extend_from_slice(bc_res);
    res
}

#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn solve_newton(
    fun: BvpFun<'_>,
    bc: BvpBc<'_>,
    x: &[f64],
    h: &[f64],
    mut y: Mat,
    mut p: Vec<f64>,
    b_mat: Option<&Mat>,
    bvp_tol: f64,
    bc_tol: f64,
) -> (Mat, Vec<f64>, bool) {
    let (n, m) = (y.len(), x.len());
    let tol_r: Vec<f64> = h.iter().map(|hq| 2.0 / 3.0 * hq * 5e-2 * bvp_tol).collect();
    let (max_njev, max_iter, sigma, tau, n_trial) = (4, 8, 0.2, 0.5, 4);
    let bc_of = |y: &Mat, p: &[f64]| -> Vec<f64> {
        let ya: Vec<f64> = y.iter().map(|r| r[0]).collect();
        let yb: Vec<f64> = y.iter().map(|r| r[m - 1]).collect();
        bc(&ya, &yb, p)
    };
    let mut cl = collocation_fun(fun, &y, &p, x, h);
    let mut bc_res = bc_of(&y, &p);
    let mut res = residual_vector(&cl, &bc_res);
    let mut njev = 0;
    let mut recompute = true;
    let mut lu: Option<Lu> = None;
    let (mut step, mut cost) = (Vec::new(), 0.0);
    for _ in 0..max_iter {
        if recompute {
            let jac = system_jac(fun, bc, x, h, &y, &p, &cl, &bc_res);
            njev += 1;
            lu = Lu::new(jac);
            let Some(l) = &lu else {
                return (y, p, true);
            };
            step = l.solve(&res);
            cost = step.iter().map(|v| v * v).sum();
        }
        let l = lu.as_ref().expect("factorised");
        let mut alpha = 1.0;
        let (mut y_new, mut p_new);
        let mut step_new;
        let mut cost_new;
        let mut trial = 0;
        loop {
            y_new = y.clone();
            for j in 0..m {
                for i in 0..n {
                    y_new[i][j] -= alpha * step[j * n + i];
                }
            }
            if let Some(b) = b_mat {
                let col0: Vec<f64> = y_new.iter().map(|r| r[0]).collect();
                let nc = matvec(b, &col0);
                for i in 0..n {
                    y_new[i][0] = nc[i];
                }
            }
            p_new = p
                .iter()
                .zip(&step[m * n..])
                .map(|(a, s)| a - alpha * s)
                .collect::<Vec<_>>();
            cl = collocation_fun(fun, &y_new, &p_new, x, h);
            bc_res = bc_of(&y_new, &p_new);
            res = residual_vector(&cl, &bc_res);
            step_new = l.solve(&res);
            cost_new = step_new.iter().map(|v| v * v).sum::<f64>();
            if cost_new < (1.0 - 2.0 * alpha * sigma) * cost {
                break;
            }
            if trial < n_trial {
                alpha *= tau;
            } else {
                break;
            }
            trial += 1;
        }
        y = y_new;
        p = p_new;
        if njev == max_njev {
            break;
        }
        let col_ok = (0..n).all(|i| {
            (0..m - 1).all(|q| cl.col_res[i][q].abs() < tol_r[q] * (1.0 + cl.f_middle[i][q].abs()))
        });
        if col_ok && bc_res.iter().all(|v| v.abs() < bc_tol) {
            break;
        }
        if alpha == 1.0 {
            step = step_new;
            cost = cost_new;
            recompute = false;
        } else {
            recompute = true;
        }
    }
    (y, p, false)
}

fn create_spline(y: &Mat, yp: &Mat, x: &[f64], h: &[f64]) -> BvpSolution {
    let (n, m) = (y.len(), x.len());
    let mut c = vec![zeros(n, m - 1); 4];
    for i in 0..n {
        for q in 0..m - 1 {
            let slope = (y[i][q + 1] - y[i][q]) / h[q];
            let t = (yp[i][q] + yp[i][q + 1] - 2.0 * slope) / h[q];
            c[0][i][q] = t / h[q];
            c[1][i][q] = (slope - yp[i][q]) / h[q] - t;
            c[2][i][q] = yp[i][q];
            c[3][i][q] = y[i][q];
        }
    }
    BvpSolution { x: x.to_vec(), c }
}

fn estimate_rms_residuals(
    fun: BvpFun<'_>,
    sol: &BvpSolution,
    x: &[f64],
    h: &[f64],
    p: &[f64],
    r_middle: &Mat,
    f_middle: &Mat,
) -> Vec<f64> {
    let m1 = x.len() - 1;
    let n = r_middle.len();
    let mid: Vec<f64> = (0..m1).map(|q| x[q] + 0.5 * h[q]).collect();
    let s: Vec<f64> = h
        .iter()
        .map(|hq| 0.5 * hq * (3.0_f64 / 7.0).sqrt())
        .collect();
    let x1: Vec<f64> = mid.iter().zip(&s).map(|(a, b)| a + b).collect();
    let x2: Vec<f64> = mid.iter().zip(&s).map(|(a, b)| a - b).collect();
    let (y1, y2) = (sol.eval_mesh(&x1, 0), sol.eval_mesh(&x2, 0));
    let (y1p, y2p) = (sol.eval_mesh(&x1, 1), sol.eval_mesh(&x2, 1));
    let f1 = fun(&x1, &y1, p);
    let f2 = fun(&x2, &y2, p);
    (0..m1)
        .map(|q| {
            let (mut r1s, mut r2s, mut rms) = (0.0, 0.0, 0.0);
            for i in 0..n {
                let r1 = (y1p[i][q] - f1[i][q]) / (1.0 + f1[i][q].abs());
                let r2 = (y2p[i][q] - f2[i][q]) / (1.0 + f2[i][q].abs());
                let rm = r_middle[i][q] / (1.0 + f_middle[i][q].abs());
                r1s += r1 * r1;
                r2s += r2 * r2;
                rms += rm * rm;
            }
            (0.5 * (32.0 / 45.0 * rms + 49.0 / 90.0 * (r1s + r2s))).sqrt()
        })
        .collect()
}

fn modify_mesh(x: &[f64], insert_1: &[usize], insert_2: &[usize]) -> Vec<f64> {
    let mut out = x.to_vec();
    out.extend(insert_1.iter().map(|&i| 0.5 * (x[i] + x[i + 1])));
    out.extend(insert_2.iter().map(|&i| (2.0 * x[i] + x[i + 1]) / 3.0));
    out.extend(insert_2.iter().map(|&i| (x[i] + 2.0 * x[i + 1]) / 3.0));
    out.sort_by(f64::total_cmp);
    out
}

fn to_nd(a: &Mat) -> Result<NdArray<f64>> {
    NdArray::from_vec(
        a.iter().flatten().copied().collect(),
        &[a.len(), a[0].len()],
    )
}

/// `scipy.integrate.solve_bvp(fun, bc, x, y, p, S, tol=tol, max_nodes=max_nodes, bc_tol=bc_tol)`.
///
/// `y` is the initial guess (`n` by `m`), `p` the initial guess of the unknown parameters, `s` the matrix of the
/// singular term `S y / (x - a)`.
///
/// # Errors
/// `ValueError` for inconsistent shapes or a mesh that is not strictly increasing.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn solve_bvp(
    fun: BvpFun<'_>,
    bc: BvpBc<'_>,
    x: &[f64],
    y: &Mat,
    p: Option<&[f64]>,
    s: Option<&Mat>,
    options: &BvpOptions,
) -> Result<BvpResult> {
    if x.len() < 2 || x.windows(2).any(|w| w[1] <= w[0]) {
        return Err(value_error("`x` must be strictly increasing."));
    }
    let n = y.len();
    if n == 0 || y.iter().any(|r| r.len() != x.len()) {
        return Err(value_error(
            "`y` is expected to have as many columns as `x` has points.",
        ));
    }
    let a = x[0];
    let mut x = x.to_vec();
    let mut y = y.clone();
    let mut p: Vec<f64> = p.map(<[f64]>::to_vec).unwrap_or_default();
    let k = p.len();
    let tol = options.tol.max(100.0 * EPS);
    let bc_tol = options.bc_tol.unwrap_or(tol);
    let (b_mat, d_mat) = if let Some(sm) = s {
        if sm.len() != n || sm.iter().any(|r| r.len() != n) {
            return Err(value_error("`S` is expected to have shape (n, n)."));
        }
        let (sp, _) = pinv(&to_nd(sm)?, None, None)?;
        let spv = sp.to_vec();
        let mut b = zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let ss: f64 = (0..n).map(|l| spv[i * n + l] * sm[l][j]).sum();
                b[i][j] = if i == j { 1.0 } else { 0.0 } - ss;
            }
        }
        let ims: Mat = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { 1.0 } else { 0.0 } - sm[i][j])
                    .collect()
            })
            .collect();
        let (dp, _) = pinv(&to_nd(&ims)?, None, None)?;
        let dv = dp.to_vec();
        let d: Mat = (0..n).map(|i| dv[i * n..(i + 1) * n].to_vec()).collect();
        (Some(b), Some(d))
    } else {
        (None, None)
    };
    if let Some(b) = &b_mat {
        let col0: Vec<f64> = y.iter().map(|r| r[0]).collect();
        let nc = matvec(b, &col0);
        for i in 0..n {
            y[i][0] = nc[i];
        }
    }
    let fun_w = |xs: &[f64], yy: &Mat, pp: &[f64]| -> Mat {
        let mut f = fun(xs, yy, pp);
        if let (Some(sm), Some(d)) = (s, &d_mat) {
            let m = xs.len();
            for j in 0..m {
                let col: Vec<f64> = yy.iter().map(|r| r[j]).collect();
                if j == 0 && xs[0] == a {
                    let f0: Vec<f64> = f.iter().map(|r| r[0]).collect();
                    let nf = matvec(d, &f0);
                    for i in 0..n {
                        f[i][0] = nf[i];
                    }
                } else {
                    let sy = matvec(sm, &col);
                    for i in 0..n {
                        f[i][j] += sy[i] / (xs[j] - a);
                    }
                }
            }
        }
        f
    };
    let f0 = fun_w(&x, &y, &p);
    if f0.len() != n || f0.iter().any(|r| r.len() != x.len()) {
        return Err(value_error("`fun` return has the wrong shape."));
    }
    let ya: Vec<f64> = y.iter().map(|r| r[0]).collect();
    let yb: Vec<f64> = y.iter().map(|r| r[y[0].len() - 1]).collect();
    if bc(&ya, &yb, &p).len() != n + k {
        return Err(value_error("`bc` return has the wrong length."));
    }
    let mut h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let mut iteration = 0;
    let (mut last_yp, mut last_rms, mut last_sol);
    let status: i32 = loop {
        let m = x.len();
        let (yn, pn, singular) =
            solve_newton(&fun_w, bc, &x, &h, y, p, b_mat.as_ref(), tol, bc_tol);
        y = yn;
        p = pn;
        iteration += 1;
        let cl = collocation_fun(&fun_w, &y, &p, &x, &h);
        let ya: Vec<f64> = y.iter().map(|r| r[0]).collect();
        let yb: Vec<f64> = y.iter().map(|r| r[m - 1]).collect();
        let max_bc_res = bc(&ya, &yb, &p)
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let r_middle: Mat = cl
            .col_res
            .iter()
            .map(|row| row.iter().zip(&h).map(|(c, hq)| 1.5 * c / hq).collect())
            .collect();
        let sol = create_spline(&y, &cl.f, &x, &h);
        let rms = estimate_rms_residuals(&fun_w, &sol, &x, &h, &p, &r_middle, &cl.f_middle);
        last_yp = cl.f;
        last_rms = rms.clone();
        last_sol = sol.clone();
        if singular {
            break 2;
        }
        let insert_1: Vec<usize> = (0..rms.len())
            .filter(|&i| rms[i] > tol && rms[i] < 100.0 * tol)
            .collect();
        let insert_2: Vec<usize> = (0..rms.len()).filter(|&i| rms[i] >= 100.0 * tol).collect();
        let nodes_added = insert_1.len() + 2 * insert_2.len();
        if m + nodes_added > options.max_nodes {
            break 1;
        }
        if nodes_added > 0 {
            x = modify_mesh(&x, &insert_1, &insert_2);
            h = x.windows(2).map(|w| w[1] - w[0]).collect();
            y = sol.eval_mesh(&x, 0);
        } else if max_bc_res <= bc_tol {
            break 0;
        } else if iteration >= 10 {
            break 3;
        }
    };
    let message = [
        "The algorithm converged to the desired accuracy.",
        "The maximum number of mesh nodes is exceeded.",
        "A singular Jacobian encountered when solving the collocation system.",
        "The solver was unable to satisfy boundary conditions tolerance on iteration 10.",
    ][status as usize];
    Ok(BvpResult {
        sol: last_sol,
        p: if p.is_empty() { None } else { Some(p) },
        x,
        y,
        yp: last_yp,
        rms_residuals: last_rms,
        niter: iteration,
        status,
        message: message.to_string(),
        success: status == 0,
    })
}
