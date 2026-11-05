//! Constraint descriptions and quasi-Newton Hessian approximations of `scipy.optimize`: `LinearConstraint`,
//! `NonlinearConstraint`, `HessianUpdateStrategy` (with `BFGS` and `SR1`) and `LbfgsInvHessProduct`.

#![allow(clippy::needless_range_loop)]

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.optimize.LinearConstraint(A, lb, ub)`: `lb <= A x <= ub`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearConstraint {
    /// The matrix, one row per constraint.
    pub a: Vec<Vec<f64>>,
    /// The lower bounds (`-inf` for none).
    pub lb: Vec<f64>,
    /// The upper bounds (`inf` for none).
    pub ub: Vec<f64>,
}

impl LinearConstraint {
    /// The constraint `lb <= A x <= ub`.
    ///
    /// # Errors
    /// `ValueError` unless `lb` and `ub` have one entry per row of `a`.
    pub fn new(a: &[Vec<f64>], lb: &[f64], ub: &[f64]) -> Result<Self> {
        if lb.len() != a.len() || ub.len() != a.len() {
            return Err(value_error(
                "`lb` and `ub` must have one entry per row of `A`",
            ));
        }
        Ok(Self {
            a: a.to_vec(),
            lb: lb.to_vec(),
            ub: ub.to_vec(),
        })
    }

    /// `(A x - lb, ub - A x)`: both non-negative where the constraint holds.
    ///
    /// # Errors
    /// `ValueError` for an `x` of the wrong length.
    pub fn residual(&self, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        if self.a.iter().any(|r| r.len() != x.len()) {
            return Err(value_error("x has the wrong length"));
        }
        let ax: Vec<f64> = self
            .a
            .iter()
            .map(|r| r.iter().zip(x).map(|(p, q)| p * q).sum())
            .collect();
        Ok((
            ax.iter().zip(&self.lb).map(|(v, l)| v - l).collect(),
            ax.iter().zip(&self.ub).map(|(v, u)| u - v).collect(),
        ))
    }
}

/// The function of a [`NonlinearConstraint`].
pub type ConstraintFunction = Box<dyn Fn(&[f64]) -> Vec<f64>>;

/// `scipy.optimize.NonlinearConstraint(fun, lb, ub)`: `lb <= fun(x) <= ub`.
pub struct NonlinearConstraint {
    /// The constraint function.
    pub fun: ConstraintFunction,
    /// The lower bounds.
    pub lb: Vec<f64>,
    /// The upper bounds.
    pub ub: Vec<f64>,
}

impl std::fmt::Debug for NonlinearConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonlinearConstraint")
            .field("lb", &self.lb)
            .field("ub", &self.ub)
            .finish_non_exhaustive()
    }
}

impl NonlinearConstraint {
    /// The constraint `lb <= fun(x) <= ub`.
    #[must_use]
    pub fn new(fun: impl Fn(&[f64]) -> Vec<f64> + 'static, lb: &[f64], ub: &[f64]) -> Self {
        Self {
            fun: Box::new(fun),
            lb: lb.to_vec(),
            ub: ub.to_vec(),
        }
    }

    /// `(fun(x) - lb, ub - fun(x))`.
    #[must_use]
    pub fn residual(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let v = (self.fun)(x);
        (
            v.iter().zip(&self.lb).map(|(a, l)| a - l).collect(),
            v.iter().zip(&self.ub).map(|(a, u)| u - a).collect(),
        )
    }
}

/// Whether a Hessian approximation stores the Hessian or its inverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApproxType {
    /// The Hessian.
    Hess,
    /// The inverse Hessian.
    InvHess,
}

/// `scipy.optimize.HessianUpdateStrategy`: a quasi-Newton approximation of a Hessian or its inverse.
pub trait HessianUpdateStrategy {
    /// Resets to the identity of order `n`.
    fn initialize(&mut self, n: usize, approx_type: ApproxType);
    /// Updates with a step and the change of the gradient.
    fn update(&mut self, delta_x: &[f64], delta_grad: &[f64]);
    /// The product of the approximation with `p`.
    fn dot(&self, p: &[f64]) -> Vec<f64>;
    /// The approximation as a dense matrix.
    fn get_matrix(&self) -> Vec<Vec<f64>>;
}

fn dotp(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Debug)]
struct Full {
    approx: ApproxType,
    n: usize,
    m: Vec<Vec<f64>>,
    first: bool,
    init_scale: Option<f64>,
}

impl Full {
    fn new(init_scale: Option<f64>) -> Self {
        Self {
            approx: ApproxType::Hess,
            n: 0,
            m: Vec::new(),
            first: true,
            init_scale,
        }
    }

    fn initialize(&mut self, n: usize, approx: ApproxType) {
        self.n = n;
        self.approx = approx;
        self.first = true;
        self.m = (0..n)
            .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
    }

    fn auto_scale(&self, dx: &[f64], dg: &[f64]) -> f64 {
        let (s2, y2, ys) = (dotp(dx, dx), dotp(dg, dg), dotp(dg, dx).abs());
        if ys == 0.0 || y2 == 0.0 || s2 == 0.0 {
            return 1.0;
        }
        if self.approx == ApproxType::Hess {
            y2 / ys
        } else {
            ys / y2
        }
    }

    fn mul(&self, p: &[f64]) -> Vec<f64> {
        self.m.iter().map(|r| dotp(r, p)).collect()
    }

    fn rank1(&mut self, alpha: f64, v: &[f64]) {
        for i in 0..self.n {
            for j in 0..self.n {
                self.m[i][j] += alpha * v[i] * v[j];
            }
        }
    }

    /// The common start of an update; `false` when the step or the gradient change vanishes.
    fn begin(&mut self, dx: &[f64], dg: &[f64]) -> bool {
        if dx.iter().all(|v| *v == 0.0) || dg.iter().all(|v| *v == 0.0) {
            return false;
        }
        if self.first {
            let scale = self.init_scale.unwrap_or_else(|| self.auto_scale(dx, dg));
            for row in &mut self.m {
                for v in row.iter_mut() {
                    *v *= scale;
                }
            }
            self.first = false;
        }
        true
    }
}

/// `scipy.optimize.BFGS(exception_strategy, min_curvature, init_scale)`.
#[derive(Clone, Debug)]
pub struct Bfgs {
    full: Full,
    damp: bool,
    min_curvature: f64,
}

impl Bfgs {
    /// The BFGS update; `damp_update` interpolates instead of skipping when the curvature condition fails, and `init_scale` is the
    /// scale of the initial identity (automatic when `None`).
    #[must_use]
    pub fn new(damp_update: bool, min_curvature: Option<f64>, init_scale: Option<f64>) -> Self {
        Self {
            full: Full::new(init_scale),
            damp: damp_update,
            min_curvature: min_curvature.unwrap_or(if damp_update { 0.2 } else { 1e-8 }),
        }
    }
}

impl HessianUpdateStrategy for Bfgs {
    fn initialize(&mut self, n: usize, approx_type: ApproxType) {
        self.full.initialize(n, approx_type);
    }

    fn update(&mut self, delta_x: &[f64], delta_grad: &[f64]) {
        if !self.full.begin(delta_x, delta_grad) {
            return;
        }
        let (w, mut z) = if self.full.approx == ApproxType::Hess {
            (delta_x.to_vec(), delta_grad.to_vec())
        } else {
            (delta_grad.to_vec(), delta_x.to_vec())
        };
        let mut wz = dotp(&w, &z);
        let mut mw = self.full.mul(&w);
        let mut wmw = dotp(&mw, &w);
        if wmw <= 0.0 {
            let scale = self.full.auto_scale(delta_x, delta_grad);
            let n = self.full.n;
            self.full.m = (0..n)
                .map(|i| (0..n).map(|j| if i == j { scale } else { 0.0 }).collect())
                .collect();
            mw = self.full.mul(&w);
            wmw = dotp(&mw, &w);
        }
        if wz <= self.min_curvature * wmw {
            if !self.damp {
                return;
            }
            let factor = (1.0 - self.min_curvature) / (1.0 - wz / wmw);
            z = z
                .iter()
                .zip(&mw)
                .map(|(zi, mi)| factor * zi + (1.0 - factor) * mi)
                .collect();
            wz = dotp(&w, &z);
        }
        if self.full.approx == ApproxType::Hess {
            self.full.rank1(1.0 / wz, &z);
            self.full.rank1(-1.0 / wmw, &mw);
        } else {
            // H += -(s Hy^T + Hy s^T) / ys + (ys + yHy) / ys^2 s s^T, with s = z and Hy = Mw
            let n = self.full.n;
            for i in 0..n {
                for j in 0..n {
                    self.full.m[i][j] +=
                        -(z[i] * mw[j] + mw[i] * z[j]) / wz + (wz + wmw) / (wz * wz) * z[i] * z[j];
                }
            }
        }
    }

    fn dot(&self, p: &[f64]) -> Vec<f64> {
        self.full.mul(p)
    }

    fn get_matrix(&self) -> Vec<Vec<f64>> {
        self.full.m.clone()
    }
}

/// `scipy.optimize.SR1(min_denominator, init_scale)`.
#[derive(Clone, Debug)]
pub struct Sr1 {
    full: Full,
    min_denominator: f64,
}

impl Sr1 {
    /// The symmetric rank-one update (skipped when the denominator is below `min_denominator` times the vector norms).
    #[must_use]
    pub fn new(min_denominator: f64, init_scale: Option<f64>) -> Self {
        Self {
            full: Full::new(init_scale),
            min_denominator,
        }
    }
}

impl HessianUpdateStrategy for Sr1 {
    fn initialize(&mut self, n: usize, approx_type: ApproxType) {
        self.full.initialize(n, approx_type);
    }

    fn update(&mut self, delta_x: &[f64], delta_grad: &[f64]) {
        if !self.full.begin(delta_x, delta_grad) {
            return;
        }
        let (w, z) = if self.full.approx == ApproxType::Hess {
            (delta_x, delta_grad)
        } else {
            (delta_grad, delta_x)
        };
        let mw = self.full.mul(w);
        let zm: Vec<f64> = z.iter().zip(&mw).map(|(a, b)| a - b).collect();
        let denom = dotp(w, &zm);
        if denom.abs() <= self.min_denominator * dotp(w, w).sqrt() * dotp(&zm, &zm).sqrt() {
            return;
        }
        self.full.rank1(1.0 / denom, &zm);
    }

    fn dot(&self, p: &[f64]) -> Vec<f64> {
        self.full.mul(p)
    }

    fn get_matrix(&self) -> Vec<Vec<f64>> {
        self.full.m.clone()
    }
}

/// `scipy.optimize.LbfgsInvHessProduct(sk, yk)`: the L-BFGS approximation of the inverse Hessian as an operator.
#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsInvHessProduct {
    sk: Vec<Vec<f64>>,
    yk: Vec<Vec<f64>>,
    rho: Vec<f64>,
}

impl LbfgsInvHessProduct {
    /// The operator from the stored steps `sk` and gradient changes `yk` (one row per correction).
    ///
    /// # Errors
    /// `ValueError` for `sk` and `yk` of different shapes.
    pub fn new(sk: &[Vec<f64>], yk: &[Vec<f64>]) -> Result<Self> {
        if sk.len() != yk.len() || sk.iter().zip(yk).any(|(a, b)| a.len() != b.len()) {
            return Err(value_error("sk and yk must have matching shapes"));
        }
        let rho = sk.iter().zip(yk).map(|(s, y)| 1.0 / dotp(y, s)).collect();
        Ok(Self {
            sk: sk.to_vec(),
            yk: yk.to_vec(),
            rho,
        })
    }

    /// The product with `x` (the two-loop recursion).
    #[must_use]
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let k = self.sk.len();
        let mut q = x.to_vec();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            alpha[i] = self.rho[i] * dotp(&self.sk[i], &q);
            for (qj, yj) in q.iter_mut().zip(&self.yk[i]) {
                *qj -= alpha[i] * yj;
            }
        }
        let mut r = q;
        for i in 0..k {
            let beta = self.rho[i] * dotp(&self.yk[i], &r);
            for (rj, sj) in r.iter_mut().zip(&self.sk[i]) {
                *rj += sj * (alpha[i] - beta);
            }
        }
        r
    }

    /// The dense matrix.
    #[must_use]
    pub fn todense(&self) -> Vec<Vec<f64>> {
        let n = self.sk.first().map_or(0, Vec::len);
        let cols: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                self.matvec(
                    &(0..n)
                        .map(|i| f64::from(u8::from(i == j)))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        (0..n)
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect()
    }
}

/// A Jacobian approximation used by the nonlinear solvers (`scipy.optimize.nonlin.Jacobian`): it can multiply by, and solve with,
/// the matrix it represents.
pub trait Jacobian {
    /// `J v`.
    fn matvec(&self, v: &[f64]) -> Vec<f64>;
    /// `J^-1 v`.
    fn solve(&self, v: &[f64]) -> Vec<f64>;
}

/// `scipy.optimize.InverseJacobian(jacobian)`: a wrapper whose `matvec` is the wrapped Jacobian's `solve`, so that it multiplies by
/// the inverse matrix.
#[derive(Clone, Copy, Debug)]
pub struct InverseJacobian<J: Jacobian> {
    jacobian: J,
}

impl<J: Jacobian> InverseJacobian<J> {
    /// The inverse of `jacobian`.
    pub fn new(jacobian: J) -> Self {
        Self { jacobian }
    }

    /// `matvec(v)`: `J^-1 v`, computed by the wrapped Jacobian's `solve`.
    pub fn matvec(&self, v: &[f64]) -> Vec<f64> {
        self.jacobian.solve(v)
    }

    /// The Jacobian that was wrapped.
    pub fn inner(&self) -> &J {
        &self.jacobian
    }
}
