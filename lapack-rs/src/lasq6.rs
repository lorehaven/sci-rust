//! Computes one dqd (shift equal to zero) transform in ping-pong form.
//!
//! With protection against underflow and overflow. Used by the bidiagonal
//! SVD iteration (`bdsqr`, not yet implemented in this crate).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasq6` computes one dqd (shift equal to zero) transform in ping-pong
//! form, with protection against underflow and overflow.
//!
//! # Arguments
//! - `i0`, `n0`: The first and last index of the active block.
//! - `z`: The qd array, dimension `4*n`. `EMIN` is stored in `z(4*n0)` to
//!   avoid an extra argument, matching the reference.
//! - `pp`: `0` for ping, `1` for pong.
//! - `dmin`, `dmin1`, `dmin2`, `dn`, `dnm1`, `dnm2`: Outputs - see the
//!   reference's own per-argument documentation. Left untouched if
//!   `n0 - i0 - 1 <= 0` (a quick return the reference itself takes before
//!   writing any of them, so - like every out-parameter in this crate that
//!   mirrors a Fortran `SUBROUTINE`'s `[out]` argument rather than a
//!   validated return value - the caller's own storage is simply not
//!   written to, exactly as passing a bare `DOUBLE PRECISION` by reference
//!   into a subroutine that returns early would leave it).
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lamch::{MachineParam, dlamch, slamch};

/// Real Single Precision implementation of `lasq6`
#[allow(clippy::too_many_arguments)]
pub fn slasq6(
    i0: i32,
    n0: i32,
    z: &mut FortranArray<f32>,
    pp: i32,
    dmin: &mut f32,
    dmin1: &mut f32,
    dmin2: &mut f32,
    dn: &mut f32,
    dnm1: &mut f32,
    dnm2: &mut f32,
) {
    lasq6(
        i0,
        n0,
        z,
        pp,
        dmin,
        dmin1,
        dmin2,
        dn,
        dnm1,
        dnm2,
        slamch(MachineParam::SafeMin),
    );
}

/// Real Double Precision implementation of `lasq6`
#[allow(clippy::too_many_arguments)]
pub fn dlasq6(
    i0: i32,
    n0: i32,
    z: &mut FortranArray<f64>,
    pp: i32,
    dmin: &mut f64,
    dmin1: &mut f64,
    dmin2: &mut f64,
    dn: &mut f64,
    dnm1: &mut f64,
    dnm2: &mut f64,
) {
    lasq6(
        i0,
        n0,
        z,
        pp,
        dmin,
        dmin1,
        dmin2,
        dn,
        dnm1,
        dnm2,
        dlamch(MachineParam::SafeMin),
    );
}

#[allow(clippy::too_many_arguments, clippy::float_cmp)]
fn lasq6<T: Number + num_core::traits::Float>(
    i0: i32,
    n0: i32,
    z: &mut FortranArray<T>,
    pp: i32,
    dmin: &mut T,
    dmin1: &mut T,
    dmin2: &mut T,
    dn: &mut T,
    dnm1: &mut T,
    dnm2: &mut T,
    safmin: T,
) {
    let zero = T::zero();
    if n0 - i0 - 1 <= 0 {
        return;
    }

    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z[j4 + 4];
    let mut d = z[j4];
    *dmin = d;

    // The reference's own `DO J4 = 4*I0, ...` re-initialises J4 as the
    // loop's control variable here, independently of the value it was just
    // used for above.
    j4 = 4 * i0;
    if pp == 0 {
        while j4 <= 4 * (n0 - 3) {
            z[j4 - 2] = d + z[j4 - 1];
            if z[j4 - 2] == zero {
                z[j4] = zero;
                d = z[j4 + 1];
                *dmin = d;
                emin = zero;
            } else if safmin * z[j4 + 1] < z[j4 - 2] && safmin * z[j4 - 2] < z[j4 + 1] {
                let temp = z[j4 + 1] / z[j4 - 2];
                z[j4] = z[j4 - 1] * temp;
                d *= temp;
            } else {
                z[j4] = z[j4 + 1] * (z[j4 - 1] / z[j4 - 2]);
                d = z[j4 + 1] * (d / z[j4 - 2]);
            }
            *dmin = dmin.min(d);
            emin = emin.min(z[j4]);
            j4 += 4;
        }
    } else {
        while j4 <= 4 * (n0 - 3) {
            z[j4 - 3] = d + z[j4];
            if z[j4 - 3] == zero {
                z[j4 - 1] = zero;
                d = z[j4 + 2];
                *dmin = d;
                emin = zero;
            } else if safmin * z[j4 + 2] < z[j4 - 3] && safmin * z[j4 - 3] < z[j4 + 2] {
                let temp = z[j4 + 2] / z[j4 - 3];
                z[j4 - 1] = z[j4] * temp;
                d *= temp;
            } else {
                z[j4 - 1] = z[j4 + 2] * (z[j4] / z[j4 - 3]);
                d = z[j4 + 2] * (d / z[j4 - 3]);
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
    if z[j4 - 2] == zero {
        z[j4] = zero;
        *dnm1 = z[j4p2 + 2];
        *dmin = *dnm1;
        emin = zero;
    } else if safmin * z[j4p2 + 2] < z[j4 - 2] && safmin * z[j4 - 2] < z[j4p2 + 2] {
        let temp = z[j4p2 + 2] / z[j4 - 2];
        z[j4] = z[j4p2] * temp;
        *dnm1 = *dnm2 * temp;
    } else {
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dnm1 = z[j4p2 + 2] * (*dnm2 / z[j4 - 2]);
    }
    *dmin = dmin.min(*dnm1);

    *dmin1 = *dmin;
    j4 += 4;
    j4p2 = j4 + 2 * pp - 1;
    z[j4 - 2] = *dnm1 + z[j4p2];
    if z[j4 - 2] == zero {
        z[j4] = zero;
        *dn = z[j4p2 + 2];
        *dmin = *dn;
        emin = zero;
    } else if safmin * z[j4p2 + 2] < z[j4 - 2] && safmin * z[j4 - 2] < z[j4p2 + 2] {
        let temp = z[j4p2 + 2] / z[j4 - 2];
        z[j4] = z[j4p2] * temp;
        *dn = *dnm1 * temp;
    } else {
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dn = z[j4p2 + 2] * (*dnm1 / z[j4 - 2]);
    }
    *dmin = dmin.min(*dn);

    z[j4 + 2] = *dn;
    z[4 * n0 - pp] = emin;
}
