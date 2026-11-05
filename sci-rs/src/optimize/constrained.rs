//! Constrained minimisation: `minimize` with equality and inequality constraints and bounds.
//!
//! SciPy offers SLSQP, COBYLA and trust-constr for this. This is a different method that finds the same constrained minimiser: a
//! Powell-Hestenes-Rockafellar augmented Lagrangian whose subproblems are solved by the projected L-BFGS of [`lbfgsb`], so the
//! bounds are handled exactly and the constraints through their multipliers. The iterates differ from SciPy's; the solution is
//! compared with SciPy's to the tolerance of the constraints.

use super::minimize::{Bounds, LbfgsbOptions, OptimizeResult, lbfgsb};
use crate::{ErrorKind, NumError, Result};

/// The kind of a constraint on a vector function `c(x)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintKind {
    /// `c(x) == 0`.
    Eq,
    /// `c(x) >= 0` (SciPy's convention).
    Ineq,
}

/// The function of a [`Constraint`].
pub type ConstraintFn<'a> = Box<dyn FnMut(&[f64]) -> Vec<f64> + 'a>;

/// A constraint: a vector function and what it must satisfy.
pub struct Constraint<'a> {
    /// The function `c(x)`.
    pub fun: ConstraintFn<'a>,
    /// Whether `c(x) == 0` or `c(x) >= 0`.
    pub kind: ConstraintKind,
}

impl std::fmt::Debug for Constraint<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

/// The options of [`minimize_constrained`].
#[derive(Clone, Debug)]
pub struct ConstrainedOptions {
    /// The largest violation of a constraint that is accepted (`1e-8`).
    pub ctol: f64,
    /// The largest number of outer iterations (`100`).
    pub maxiter: usize,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for ConstrainedOptions {
    fn default() -> Self {
        Self {
            ctol: 1e-8,
            maxiter: 100,
            bounds: None,
        }
    }
}

/// Minimises `fun(x)` subject to the constraints and bounds, by an augmented Lagrangian.
///
/// # Errors
/// `ValueError` for reversed bounds.
pub fn minimize_constrained(
    mut fun: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    constraints: &mut [Constraint<'_>],
    options: &ConstrainedOptions,
) -> Result<OptimizeResult> {
    if let Some(b) = &options.bounds
        && (b.lb.len() != x0.len() || b.ub.len() != x0.len())
    {
        return Err(NumError::new(
            ErrorKind::Value,
            "bounds do not match the number of variables",
        ));
    }
    // one multiplier for every component of every constraint
    let sizes: Vec<usize> = constraints.iter_mut().map(|c| (c.fun)(x0).len()).collect();
    let mut lambda: Vec<Vec<f64>> = sizes.iter().map(|&m| vec![0.0; m]).collect();
    let mut rho = 10.0;
    let mut x = x0.to_vec();
    let mut nfev = 0usize;
    let mut nit = 0usize;
    let mut last_violation = f64::INFINITY;
    let inner = LbfgsbOptions {
        ftol: 1e-15,
        gtol: 1e-9,
        maxiter: 5000,
        maxfun: 100_000,
        eps: 1e-9,
        bounds: options.bounds.clone(),
        ..LbfgsbOptions::default()
    };
    let mut status = 1;
    let mut message = "Maximum number of iterations has been exceeded.".to_string();
    for outer in 0..options.maxiter {
        nit = outer + 1;
        let lam = lambda.clone();
        let r = rho;
        {
            let mut aug = |z: &[f64]| -> f64 {
                nfev += 1;
                let mut value = fun(z);
                for (c, l) in constraints.iter_mut().zip(&lam) {
                    for (vi, li) in (c.fun)(z).iter().zip(l) {
                        value += match c.kind {
                            ConstraintKind::Eq => li * vi + 0.5 * r * vi * vi,
                            ConstraintKind::Ineq => {
                                let t = (li - r * vi).max(0.0);
                                (t * t - li * li) / (2.0 * r)
                            }
                        };
                    }
                }
                value
            };
            x = lbfgsb(&mut aug, None, &x, &inner)?.x;
        }
        // the violation, with complementarity for the inequalities; then the multipliers
        let mut worst = 0.0_f64;
        for (c, l) in constraints.iter_mut().zip(lambda.iter_mut()) {
            for (vi, li) in (c.fun)(&x).iter().zip(l.iter_mut()) {
                match c.kind {
                    ConstraintKind::Eq => {
                        worst = worst.max(vi.abs());
                        *li += rho * vi;
                    }
                    ConstraintKind::Ineq => {
                        worst = worst.max(vi.min(*li / rho).abs());
                        *li = (*li - rho * vi).max(0.0);
                    }
                }
            }
        }
        if worst <= options.ctol {
            status = 0;
            message = "Optimization terminated successfully.".to_string();
            break;
        }
        if worst > 0.25 * last_violation {
            rho = (rho * 10.0).min(1e12);
        }
        last_violation = worst;
    }
    let f = fun(&x);
    Ok(OptimizeResult {
        x,
        fun: f,
        jac: None,
        hess_inv: None,
        nit,
        nfev,
        njev: 0,
        status,
        success: status == 0,
        message,
        final_simplex: None,
    })
}
