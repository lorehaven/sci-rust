//! Computes one dqds transform in ping-pong form.
//!
//! One version for IEEE machines and another for non-IEEE machines. Used by
//! the bidiagonal SVD iteration (`bdsqr`, not yet implemented in this
//! crate).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasq5` computes one dqds transform in ping-pong form, one version for
//! IEEE machines and another for non-IEEE machines.
//!
//! # Arguments
//! - `i0`, `n0`: The first and last index of the active block.
//! - `z`: The qd array, dimension `4*n`. `EMIN` is stored in `z(4*n0)` to
//!   avoid an extra argument, matching the reference.
//! - `pp`: `0` for ping, `1` for pong.
//! - `tau`: `[in,out]` - the shift. Set to exactly zero on return if it was
//!   below `eps*(sigma+tau)/2` (the reference modifies its `TAU` argument
//!   the same way, and [`crate::lasq3`] relies on seeing that).
//! - `sigma`: The accumulated shift up to this step.
//! - `dmin`, `dmin1`, `dmin2`, `dn`, `dnm1`, `dnm2`: Outputs - see the
//!   reference's own per-argument documentation. Left untouched on every
//!   early return the reference itself takes (the initial quick return, and
//!   - in the non-IEEE form - the guards against a negative `d`), exactly
//!   as passing a bare `DOUBLE PRECISION` by reference into a subroutine
//!   that returns early would leave it; see [`crate::lasq6`]'s equivalent
//!   note.
//! - `ieee`: Selects IEEE-safe division-based arithmetic, matching the
//!   reference's `IEEE` flag.
//! - `eps`: The rounding unit. [`crate::lasq3`] passes `lamch('Precision')`
//!   (`eps * base`) here, *not* `lamch('Eps')`.
//!
//! # Note
//! The reference is two near-duplicate copies of the same sweep - one
//! reached when `TAU` is (or becomes, after thresholding against `SIGMA`)
//! exactly zero, the other when it is not - differing in exactly one
//! respect: the zero-`TAU` copy flushes any `d` that drops below
//! `DTHRESH = eps*(sigma+tau)` to exactly zero as it goes, the other
//! doesn't. Since the zero-`TAU` copy still literally computes `D - TAU`
//! (algebraically a no-op, and `x - 0.0 = x` bit-for-bit in IEEE 754), the
//! two copies are the same arithmetic under a single `flush` flag rather
//! than duplicated code, the same simplification [`crate::larfx`] makes for
//! its own order-1..10 special cases. This function is part of the LAPACK
//! library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of `lasq5`
#[allow(clippy::too_many_arguments)]
pub fn slasq5(
    i0: i32,
    n0: i32,
    z: &mut FortranArray<f32>,
    pp: i32,
    tau: &mut f32,
    sigma: f32,
    dmin: &mut f32,
    dmin1: &mut f32,
    dmin2: &mut f32,
    dn: &mut f32,
    dnm1: &mut f32,
    dnm2: &mut f32,
    ieee: bool,
    eps: f32,
) {
    lasq5(
        i0, n0, z, pp, tau, sigma, dmin, dmin1, dmin2, dn, dnm1, dnm2, ieee, eps,
    );
}

/// Real Double Precision implementation of `lasq5`
#[allow(clippy::too_many_arguments)]
pub fn dlasq5(
    i0: i32,
    n0: i32,
    z: &mut FortranArray<f64>,
    pp: i32,
    tau: &mut f64,
    sigma: f64,
    dmin: &mut f64,
    dmin1: &mut f64,
    dmin2: &mut f64,
    dn: &mut f64,
    dnm1: &mut f64,
    dnm2: &mut f64,
    ieee: bool,
    eps: f64,
) {
    lasq5(
        i0, n0, z, pp, tau, sigma, dmin, dmin1, dmin2, dn, dnm1, dnm2, ieee, eps,
    );
}

#[allow(clippy::too_many_arguments, clippy::float_cmp)]
fn lasq5<T: Number + num_core::traits::Float>(
    i0: i32,
    n0: i32,
    z: &mut FortranArray<T>,
    pp: i32,
    tau_io: &mut T,
    sigma: T,
    dmin: &mut T,
    dmin1: &mut T,
    dmin2: &mut T,
    dn: &mut T,
    dnm1: &mut T,
    dnm2: &mut T,
    ieee: bool,
    eps: T,
) {
    let zero = T::zero();
    let half = T::from(0.5).expect("0.5 fits every Float");

    if n0 - i0 - 1 <= 0 {
        return;
    }

    let mut tau = *tau_io;
    let dthresh = eps * (sigma + tau);
    if tau < dthresh * half {
        tau = zero;
    }
    // TAU is an in/out argument in the reference: the thresholded value is
    // what the caller sees (and what lasq3 adds into sigma/desig).
    *tau_io = tau;
    let flush = tau == zero;

    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z[j4 + 4];
    let mut d = z[j4] - tau;
    *dmin = d;
    *dmin1 = -z[j4];

    // The reference's own `DO J4 = 4*I0, ...` re-initialises J4 as the
    // loop's control variable here, independently of the value it was just
    // used for above.
    j4 = 4 * i0;
    if ieee {
        if pp == 0 {
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 2] = d + z[j4 - 1];
                let temp = z[j4 + 1] / z[j4 - 2];
                d = d * temp - tau;
                if flush && d < dthresh {
                    d = zero;
                }
                *dmin = dmin.min(d);
                z[j4] = z[j4 - 1] * temp;
                emin = z[j4].min(emin);
                j4 += 4;
            }
        } else {
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 3] = d + z[j4];
                let temp = z[j4 + 2] / z[j4 - 3];
                d = d * temp - tau;
                if flush && d < dthresh {
                    d = zero;
                }
                *dmin = dmin.min(d);
                z[j4 - 1] = z[j4] * temp;
                emin = z[j4 - 1].min(emin);
                j4 += 4;
            }
        }

        // Unroll last two steps.
        *dnm2 = d;
        *dmin2 = *dmin;
        j4 = 4 * (n0 - 2) - pp;
        let mut j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm2 + z[j4p2];
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dnm1 = z[j4p2 + 2] * (*dnm2 / z[j4 - 2]) - tau;
        *dmin = dmin.min(*dnm1);

        *dmin1 = *dmin;
        j4 += 4;
        j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm1 + z[j4p2];
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dn = z[j4p2 + 2] * (*dnm1 / z[j4 - 2]) - tau;
    } else {
        j4 = 4 * i0;
        if pp == 0 {
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 2] = d + z[j4 - 1];
                if d < zero {
                    return;
                }
                z[j4] = z[j4 + 1] * (z[j4 - 1] / z[j4 - 2]);
                d = z[j4 + 1] * (d / z[j4 - 2]) - tau;
                if flush && d < dthresh {
                    d = zero;
                }
                *dmin = dmin.min(d);
                emin = emin.min(z[j4]);
                j4 += 4;
            }
        } else {
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 3] = d + z[j4];
                if d < zero {
                    return;
                }
                z[j4 - 1] = z[j4 + 2] * (z[j4] / z[j4 - 3]);
                d = z[j4 + 2] * (d / z[j4 - 3]) - tau;
                if flush && d < dthresh {
                    d = zero;
                }
                *dmin = dmin.min(d);
                emin = emin.min(z[j4 - 1]);
                j4 += 4;
            }
        }

        // Unroll last two steps.
        *dnm2 = d;
        *dmin2 = *dmin;
        j4 = 4 * (n0 - 2) - pp;
        let mut j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm2 + z[j4p2];
        if *dnm2 < zero {
            return;
        }
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dnm1 = z[j4p2 + 2] * (*dnm2 / z[j4 - 2]) - tau;
        *dmin = dmin.min(*dnm1);

        *dmin1 = *dmin;
        j4 += 4;
        j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm1 + z[j4p2];
        if *dnm1 < zero {
            return;
        }
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dn = z[j4p2 + 2] * (*dnm1 / z[j4 - 2]) - tau;
    }
    *dmin = dmin.min(*dn);

    z[j4 + 2] = *dn;
    z[4 * n0 - pp] = emin;
}
