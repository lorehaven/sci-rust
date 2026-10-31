//! Computes the square root of an eigenvalue of a positive symmetric
//! rank-one modification of a 2-by-2 diagonal matrix, in closed form.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd5` computes the square root of the `i`-th eigenvalue of
//! `diag(d)*diag(d) + rho * z * zᵀ`, assuming `0 <= d[0] < d[1]`,
//! `rho > 0`, and `z` has unit Euclidean norm. Used by the bidiagonal SVD
//! divide-and-conquer solver, `sbdsdc`. Closely related to
//! [`crate::laed5`] (same 2-by-2 rank-one shape, over squared rather than
//! linear diagonal entries), but returns unnormalised outputs the caller
//! combines further, rather than a normalised eigenvector.
//!
//! # Arguments
//! - `i`: Which eigenvalue to compute: `1` or `2`.
//! - `d`: The original values, `0 <= d[0] < d[1]`.
//! - `z`: The rank-one update vector; unit Euclidean norm is assumed.
//! - `delta`: On exit, `delta[j] = d[j] - dsigma` - **not** normalised
//!   (unlike [`crate::laed5`]'s `delta`): the reference's own final
//!   normalisation step is written out but commented out, since the
//!   caller wants `d[j] - dsigma` and `d[j] + dsigma` (via `work`)
//!   directly rather than a unit eigenvector.
//! - `rho`: The scalar in the rank-one update; assumed `> 0`.
//! - `work`: On exit, `work[j] = d[j] + dsigma`.
//!
//! # Returns
//! `dsigma`, the computed `i`-th singular value (the positive square root
//! of the `i`-th eigenvalue).
//!
//! # Note
//! `tau` is computed in two stages: first as `dsigma**2 - d[k]**2` (via the
//! same quadratic-formula case split as [`crate::laed5`]'s `tau`, over
//! `delsq = d[1]**2 - d[0]**2` in place of `laed5`'s linear `del`), then
//! rescaled to `dsigma - d[k]` by dividing by `d[k] + sqrt(d[k]**2 + tau)`
//! - avoiding the cancellation `d[k] + tau_stage1 - d[k]` would otherwise
//! risk. This function is part of the LAPACK library.

/// Real Single Precision implementation of `lasd5`
#[must_use]
pub fn slasd5(
    i: i32,
    d: &[f32; 2],
    z: &[f32; 2],
    delta: &mut [f32; 2],
    rho: f32,
    work: &mut [f32; 2],
) -> f32 {
    lasd5(i, d, z, delta, rho, work)
}

/// Real Double Precision implementation of `lasd5`
#[must_use]
pub fn dlasd5(
    i: i32,
    d: &[f64; 2],
    z: &[f64; 2],
    delta: &mut [f64; 2],
    rho: f64,
    work: &mut [f64; 2],
) -> f64 {
    lasd5(i, d, z, delta, rho, work)
}

/// See [`crate::laed5`]'s equivalent note: the discriminant terms below are
/// the standard quadratic formula, not a `four*b` typo.
#[allow(clippy::too_many_arguments, clippy::suspicious_operation_groupings)]
fn lasd5<T: num_core::traits::Float>(
    i: i32,
    d: &[T; 2],
    z: &[T; 2],
    delta: &mut [T; 2],
    rho: T,
    work: &mut [T; 2],
) -> T {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let three = two + one;
    let four = two + two;

    let del = d[1] - d[0];
    let delsq = del * (d[1] + d[0]);
    let dsigma;
    if i == 1 {
        let w = one
            + four
                * rho
                * (z[1] * z[1] / (d[0] + three * d[1]) - z[0] * z[0] / (three * d[0] + d[1]))
                / del;
        if w > zero {
            let b = delsq + rho * (z[0] * z[0] + z[1] * z[1]);
            let c = rho * z[0] * z[0] * delsq;
            // b > 0 always. tau is dsigma**2 - d[0]**2 here.
            let mut tau = two * c / (b + (b * b - four * c).abs().sqrt());
            // Rescaled to dsigma - d[0].
            tau = tau / (d[0] + (d[0] * d[0] + tau).sqrt());
            dsigma = d[0] + tau;
            delta[0] = -tau;
            delta[1] = del - tau;
            work[0] = two * d[0] + tau;
            work[1] = (d[0] + tau) + d[1];
        } else {
            let b = -delsq + rho * (z[0] * z[0] + z[1] * z[1]);
            let c = rho * z[1] * z[1] * delsq;
            // tau is dsigma**2 - d[1]**2 here.
            let mut tau = if b > zero {
                -two * c / (b + (b * b + four * c).sqrt())
            } else {
                (b - (b * b + four * c).sqrt()) / two
            };
            // Rescaled to dsigma - d[1].
            tau = tau / (d[1] + (d[1] * d[1] + tau).abs().sqrt());
            dsigma = d[1] + tau;
            delta[0] = -(del + tau);
            delta[1] = -tau;
            work[0] = d[0] + tau + d[1];
            work[1] = two * d[1] + tau;
        }
    } else {
        let b = -delsq + rho * (z[0] * z[0] + z[1] * z[1]);
        let c = rho * z[1] * z[1] * delsq;
        // tau is dsigma**2 - d[1]**2 here.
        let mut tau = if b > zero {
            (b + (b * b + four * c).sqrt()) / two
        } else {
            two * c / (-b + (b * b + four * c).sqrt())
        };
        // Rescaled to dsigma - d[1].
        tau = tau / (d[1] + (d[1] * d[1] + tau).sqrt());
        dsigma = d[1] + tau;
        delta[0] = -(del + tau);
        delta[1] = -tau;
        work[0] = d[0] + tau + d[1];
        work[1] = two * d[1] + tau;
    }
    dsigma
}
