//! Computes a root of the secular equation used by the divide-and-conquer
//! symmetric tridiagonal eigensolver.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed6` computes the positive or negative root, whichever is closer to
//! the origin, of
//!
//! ```text
//!                z(0)        z(1)        z(2)
//! f(x) =   rho + ------- + ------- + -------
//!                d(0)-x      d(1)-x      d(2)-x
//! ```
//!
//! It is assumed that if `orgati` is `true` the root lies between `d[1]`
//! and `d[2]`; otherwise it lies between `d[0]` and `d[1]`. This is called
//! by `laed4` (not yet implemented in this crate) when necessary; the root
//! sought is usually the smallest in magnitude, though in rare cases it
//! might not be.
//!
//! # Arguments
//! - `kniter`: See `laed4`'s own documentation for its significance -
//!   `2` selects an extra initial-guess refinement step below.
//! - `orgati`: If `true`, the needed root is between `d[1]` and `d[2]`;
//!   otherwise it is between `d[0]` and `d[1]`.
//! - `rho`: The constant term of `f`, above.
//! - `d`: `d[0] < d[1] < d[2]`.
//! - `z`: Every element must be positive.
//! - `finit`: The value of `f` at `0`. More accurate than evaluating `f(0)`
//!   from `d`/`z`/`rho` directly would be.
//!
//! # Returns
//! `(tau, info)`: `tau` is the computed root. `info` is `0` on success, `1`
//! if the iteration failed to converge within `40` steps - a numerical
//! outcome rather than a rejected argument (the reference never validates
//! its arguments here, so unlike most of this crate's routines there is no
//! [`crate::error::LapackError`] case to report; see that type's own docs
//! for the general convention this follows for routines that do).
//!
//! # Note
//! The reference's `GO TO 60` appears at several points once a root has
//! been accepted (early exact-zero `F`, a division-by-zero guard inside the
//! iteration, and ordinary convergence) - each is a `break` out of the
//! iteration loop below, with `info` left at `0`. Only running out of the
//! `40`-iteration budget without ever reaching one of those sets `info = 1`.
//! Every exact float comparison below (`== 0.0`, `d[i] == tau`) mirrors the
//! reference's own `.EQ.ZERO` checks bit-for-bit, hence
//! `#[allow(clippy::float_cmp)]`. This function is part of the LAPACK
//! library.

use crate::helpers::GfMaxMin;
use crate::lamch::{MachineParam, dlamch, slamch};

const MAXIT: i32 = 40;

/// Real Single Precision implementation of `laed6` (`SLAED6`).
#[must_use]
pub fn slaed6(
    kniter: i32,
    orgati: bool,
    rho: f32,
    d: &[f32; 3],
    z: &[f32; 3],
    finit: f32,
) -> (f32, i32) {
    laed6(
        kniter,
        orgati,
        rho,
        d,
        z,
        finit,
        slamch(MachineParam::Eps),
        slamch(MachineParam::Base),
        slamch(MachineParam::SafeMin),
    )
}

/// Real Double Precision implementation of `laed6` (`DLAED6`).
#[must_use]
pub fn dlaed6(
    kniter: i32,
    orgati: bool,
    rho: f64,
    d: &[f64; 3],
    z: &[f64; 3],
    finit: f64,
) -> (f64, i32) {
    laed6(
        kniter,
        orgati,
        rho,
        d,
        z,
        finit,
        dlamch(MachineParam::Eps),
        dlamch(MachineParam::Base),
        dlamch(MachineParam::SafeMin),
    )
}

/// The shared implementation. `eps`/`base`/`safmin` are threaded in from the
/// precision-specific wrappers above rather than re-derived generically, so
/// this uses exactly [`crate::lamch::slamch`]/[`crate::lamch::dlamch`]'s own
/// values (including their documented dead-branch handling) instead of a
/// second, possibly-diverging generic formula.
///
/// The reference's multiply-then-add expressions (the quadratic/cubic
/// coefficients, `ERRETM`) are kept as separate operations rather than
/// fused via `mul_add`, matching gfortran's own unfused `REAL*REAL+REAL`
/// evaluation - the same reasoning as [`crate::lartg`]'s `givens_core`,
/// hence the `suboptimal_flops` allowance.
#[allow(
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::cast_possible_truncation,
    clippy::too_many_arguments
)]
fn laed6<T: num_core::traits::Float>(
    kniter: i32,
    orgati: bool,
    rho: T,
    d: &[T; 3],
    z: &[T; 3],
    finit: T,
    eps: T,
    base: T,
    safmin: T,
) -> (T, i32) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let three = two + one;
    let four = two + two;
    let eight = four + four;

    let mut info = 0;

    let (mut lbd, mut ubd) = if orgati { (d[1], d[2]) } else { (d[0], d[1]) };
    if finit < zero {
        lbd = zero;
    } else {
        ubd = zero;
    }

    let mut tau = zero;
    if kniter == 2 {
        let (a, b, c) = if orgati {
            let temp = (d[2] - d[1]) / two;
            let c = rho + z[0] / ((d[0] - d[1]) - temp);
            let a = c * (d[1] + d[2]) + z[1] + z[2];
            let b = c * d[1] * d[2] + z[1] * d[2] + z[2] * d[1];
            (a, b, c)
        } else {
            let temp = (d[0] - d[1]) / two;
            let c = rho + z[2] / ((d[2] - d[1]) - temp);
            let a = c * (d[0] + d[1]) + z[0] + z[1];
            let b = c * d[0] * d[1] + z[0] * d[1] + z[1] * d[0];
            (a, b, c)
        };
        let m = a.abs().gmax(b.abs()).gmax(c.abs());
        let (a, b, c) = (a / m, b / m, c / m);
        tau = quadratic_root(a, b, c);

        if tau < lbd || tau > ubd {
            tau = (lbd + ubd) / two;
        }
        if d[0] == tau || d[1] == tau || d[2] == tau {
            tau = zero;
        } else {
            let temp = finit
                + tau * z[0] / (d[0] * (d[0] - tau))
                + tau * z[1] / (d[1] * (d[1] - tau))
                + tau * z[2] / (d[2] * (d[2] - tau));
            if temp <= zero {
                lbd = tau;
            } else {
                ubd = tau;
            }
            if finit.abs() <= temp.abs() {
                tau = zero;
            }
        }
    }

    // Machine parameters are threaded in from the caller (not cached) -
    // matching the reference's own note that they used to be `SAVE`d and
    // no longer are, for thread safety.
    let small1 = base.powi((safmin.log(base) / three).to_i32().unwrap_or(0));
    let sminv1 = one / small1;
    let small2 = small1 * small1;
    let sminv2 = sminv1 * sminv1;

    let temp = if orgati {
        (d[1] - tau).abs().gmin((d[2] - tau).abs())
    } else {
        (d[0] - tau).abs().gmin((d[1] - tau).abs())
    };
    let scale = temp <= small1;
    let mut dscale = *d;
    let mut zscale = *z;
    let mut sclinv = one;
    if scale {
        let (sclfac, inv) = if temp <= small2 {
            (sminv2, small2)
        } else {
            (sminv1, small1)
        };
        sclinv = inv;
        for i in 0..3 {
            dscale[i] = d[i] * sclfac;
            zscale[i] = z[i] * sclfac;
        }
        tau = tau * sclfac;
        lbd = lbd * sclfac;
        ubd = ubd * sclfac;
    }

    let mut fc = zero;
    let mut df = zero;
    let mut ddf = zero;
    for i in 0..3 {
        let temp = one / (dscale[i] - tau);
        let temp1 = zscale[i] * temp;
        fc = fc + temp1 / dscale[i];
        df = df + temp1 * temp;
        ddf = ddf + temp1 * temp * temp;
    }
    let mut f = finit + tau * fc;

    // Gragg-Thornton-Warner cubic convergent scheme: iterations rise
    // monotonically if `finit < 0` and fall monotonically if `finit > 0`.
    if f.abs() > zero {
        if f <= zero {
            lbd = tau;
        } else {
            ubd = tau;
        }

        let mut converged = false;
        for _ in 2..=MAXIT {
            let (temp1, temp2) = if orgati {
                (dscale[1] - tau, dscale[2] - tau)
            } else {
                (dscale[0] - tau, dscale[1] - tau)
            };
            let a = (temp1 + temp2) * f - temp1 * temp2 * df;
            let b = temp1 * temp2 * f;
            let c = f - (temp1 + temp2) * df + temp1 * temp2 * ddf;
            let m = a.abs().gmax(b.abs()).gmax(c.abs());
            let (a, b, c) = (a / m, b / m, c / m);
            let mut eta = quadratic_root(a, b, c);
            if f * eta >= zero {
                eta = -f / df;
            }

            tau = tau + eta;
            if tau < lbd || tau > ubd {
                tau = (lbd + ubd) / two;
            }

            fc = zero;
            df = zero;
            ddf = zero;
            let mut erretm = zero;
            let mut degenerate = false;
            for i in 0..3 {
                if dscale[i] - tau == zero {
                    degenerate = true;
                    break;
                }
                let temp = one / (dscale[i] - tau);
                let temp1 = zscale[i] * temp;
                let temp4 = temp1 / dscale[i];
                fc = fc + temp4;
                erretm = erretm + temp4.abs();
                df = df + temp1 * temp;
                ddf = ddf + temp1 * temp * temp;
            }
            if degenerate {
                converged = true;
                break;
            }
            f = finit + tau * fc;
            erretm = eight * (finit.abs() + tau.abs() * erretm) + tau.abs() * df;
            if f.abs() <= four * eps * erretm || (ubd - lbd) <= four * eps * tau.abs() {
                converged = true;
                break;
            }
            if f <= zero {
                lbd = tau;
            } else {
                ubd = tau;
            }
        }
        if !converged {
            info = 1;
        }
    }

    if scale {
        tau = tau * sclinv;
    }
    (tau, info)
}

/// Solves the quadratic `A*t^2 + B... ` - really `C*t^2 - A*t + B = 0` in
/// the reference's own rearranged form - for the root the reference always
/// wants: `B/A` when `C` is exactly zero (linear case), otherwise whichever
/// of the two quadratic-formula roots avoids cancellation (`A <= 0` takes
/// the `-` branch, `A > 0` takes the algebraically equivalent `2B/(A+..)`
/// form of the `+` branch). Shared between the initial-guess step and every
/// iteration's cubic-convergent step, which both solve this exact shape.
#[allow(clippy::float_cmp, clippy::suboptimal_flops)]
fn quadratic_root<T: num_core::traits::Float>(a: T, b: T, c: T) -> T {
    let zero = T::zero();
    let two = T::one() + T::one();
    let four = two + two;
    if c == zero {
        b / a
    } else if a <= zero {
        (a - (a * a - four * b * c).abs().sqrt()) / (two * c)
    } else {
        two * b / (a + (a * a - four * b * c).abs().sqrt())
    }
}
