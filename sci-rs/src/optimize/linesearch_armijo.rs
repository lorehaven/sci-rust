//! `scipy.optimize._linesearch.scalar_search_armijo`: Armijo backtracking with quadratic and cubic interpolation.

/// Minimises `phi(alpha)` from `alpha0` by backtracking; `None` if no step above `amin` satisfies the Armijo condition.
pub(super) fn scalar_search_armijo(
    phi: &mut dyn FnMut(f64) -> f64,
    phi0: f64,
    derphi0: f64,
    c1: f64,
    alpha0: f64,
    amin: f64,
) -> Option<f64> {
    let mut alpha0 = alpha0;
    let mut phi_a0 = phi(alpha0);
    if phi_a0 <= phi0 + c1 * alpha0 * derphi0 {
        return Some(alpha0);
    }
    let mut alpha1 = -derphi0 * alpha0 * alpha0 / 2.0 / (phi_a0 - phi0 - derphi0 * alpha0);
    let mut phi_a1 = phi(alpha1);
    if phi_a1 <= phi0 + c1 * alpha1 * derphi0 {
        return Some(alpha1);
    }
    while alpha1 > amin {
        let factor = alpha0 * alpha0 * alpha1 * alpha1 * (alpha1 - alpha0);
        let a = (alpha0 * alpha0 * (phi_a1 - phi0 - derphi0 * alpha1)
            - alpha1 * alpha1 * (phi_a0 - phi0 - derphi0 * alpha0))
            / factor;
        let b = (-alpha0.powi(3) * (phi_a1 - phi0 - derphi0 * alpha1)
            + alpha1.powi(3) * (phi_a0 - phi0 - derphi0 * alpha0))
            / factor;
        let mut alpha2 = (-b + (b * b - 3.0 * a * derphi0).abs().sqrt()) / (3.0 * a);
        let phi_a2 = phi(alpha2);
        if phi_a2 <= phi0 + c1 * alpha2 * derphi0 {
            return Some(alpha2);
        }
        if (alpha1 - alpha2) > alpha1 / 2.0 || (1.0 - alpha2 / alpha1) < 0.96 {
            alpha2 = alpha1 / 2.0;
        }
        alpha0 = alpha1;
        alpha1 = alpha2;
        phi_a0 = phi_a1;
        phi_a1 = phi_a2;
    }
    None
}
