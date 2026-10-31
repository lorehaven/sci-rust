//! Computes an eigenvalue (and its eigenvector direction) of a rank-one
//! modification of a 2-by-2 diagonal matrix, in closed form.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed5` computes the `i`-th eigenvalue of the symmetric rank-one
//! modification `diag(d) + rho * z * zᵀ` of a 2-by-2 diagonal matrix,
//! assuming `d[0] < d[1]`, `rho > 0`, and `z` has unit Euclidean norm.
//! Unlike [`crate::laed6`], both roots of the 2-by-2 secular equation have
//! closed forms, so no iteration is needed.
//!
//! # Arguments
//! - `i`: Which eigenvalue to compute: `1` or `2`.
//! - `d`: The original eigenvalues, `d[0] < d[1]`.
//! - `z`: The rank-one update vector; unit Euclidean norm is assumed.
//! - `delta`: On exit, the (unit-normalised) vector needed to construct the
//!   eigenvector for the computed eigenvalue.
//! - `rho`: The scalar in the rank-one update; assumed `> 0`.
//!
//! # Returns
//! `dlam`, the computed `i`-th eigenvalue.
//!
//! # Note
//! `I = 1` further branches on the sign of an auxiliary `w`, choosing
//! whichever of two algebraically-equivalent quadratic-formula forms keeps
//! `tau` well-conditioned (avoiding cancellation against `b`) for the root
//! nearer `d[0]` or nearer `d[1]` respectively - reproduced as the
//! reference's own case split rather than collapsed, since the two arms
//! use different formulas, not just different signs of the same one. This
//! function is part of the LAPACK library.

/// Real Single Precision implementation of `laed5`
#[must_use]
pub fn slaed5(i: i32, d: &[f32; 2], z: &[f32; 2], delta: &mut [f32; 2], rho: f32) -> f32 {
    laed5(i, d, z, delta, rho)
}

/// Real Double Precision implementation of `laed5`
#[must_use]
pub fn dlaed5(i: i32, d: &[f64; 2], z: &[f64; 2], delta: &mut [f64; 2], rho: f64) -> f64 {
    laed5(i, d, z, delta, rho)
}

/// The `b*b - four*c` / `b*b + four*c` discriminant terms below are the
/// standard quadratic formula, not a `four*b` typo - hence the
/// `suspicious_operation_groupings` allowance.
#[allow(clippy::suspicious_operation_groupings)]
fn laed5<T: num_core::traits::Float>(
    i: i32,
    d: &[T; 2],
    z: &[T; 2],
    delta: &mut [T; 2],
    rho: T,
) -> T {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let four = two + two;

    let del = d[1] - d[0];
    let dlam;
    if i == 1 {
        let w = one + two * rho * (z[1] * z[1] - z[0] * z[0]) / del;
        if w > zero {
            let b = del + rho * (z[0] * z[0] + z[1] * z[1]);
            let c = rho * z[0] * z[0] * del;
            // b > 0 always.
            let tau = two * c / (b + (b * b - four * c).abs().sqrt());
            dlam = d[0] + tau;
            delta[0] = -z[0] / tau;
            delta[1] = z[1] / (del - tau);
        } else {
            let b = -del + rho * (z[0] * z[0] + z[1] * z[1]);
            let c = rho * z[1] * z[1] * del;
            let tau = if b > zero {
                -two * c / (b + (b * b + four * c).sqrt())
            } else {
                (b - (b * b + four * c).sqrt()) / two
            };
            dlam = d[1] + tau;
            delta[0] = -z[0] / (del + tau);
            delta[1] = -z[1] / tau;
        }
    } else {
        let b = -del + rho * (z[0] * z[0] + z[1] * z[1]);
        let c = rho * z[1] * z[1] * del;
        let tau = if b > zero {
            (b + (b * b + four * c).sqrt()) / two
        } else {
            two * c / (-b + (b * b + four * c).sqrt())
        };
        dlam = d[1] + tau;
        delta[0] = -z[0] / (del + tau);
        delta[1] = -z[1] / tau;
    }
    let temp = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
    delta[0] = delta[0] / temp;
    delta[1] = delta[1] / temp;
    dlam
}
