//! Computes an approximation to the smallest eigenvalue.
//!
//! Uses values of `d` from the previous transform. Used by the bidiagonal
//! SVD iteration (`bdsqr`, not yet implemented in this crate).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasq4` computes an approximation `tau` to the smallest eigenvalue using
//! values of `d` from the previous transform.
//!
//! # Arguments
//! - `i0`, `n0`: The first and last index of the active block.
//! - `z`: The qd array, dimension `4*n0`.
//! - `pp`: `0` for ping, `1` for pong.
//! - `n0in`: The value of `n0` at the start of `EIGTEST` (the caller's own
//!   deflation-tracking counter).
//! - `dmin`, `dmin1`, `dmin2`, `dn`, `dn1`, `dn2`: `d`-value inputs from the
//!   previous transform - see the reference's own per-argument
//!   documentation.
//! - `tau`: The computed shift. Left untouched on every early return the
//!   reference itself takes - it never assigns `TAU` on any of those paths
//!   - exactly as passing a bare `DOUBLE PRECISION` by reference into a
//!   subroutine that returns early would leave it; see [`crate::lasq6`]'s
//!   equivalent note.
//! - `ttype`: Both an input (several branches read the value left over from
//!   the previous call, e.g. to detect repeated "no information" shifts)
//!   and an output (every branch that doesn't hit an early return
//!   overwrites it), matching the reference's own `[in,out]`-by-convention
//!   usage of a nominally scalar-output argument.
//! - `g`: `[in,out]`, carried between calls exactly as the reference's own
//!   docs describe - "passed as an argument in order to save its value
//!   between calls".
//!
//! # Note
//! `CNST1`/`CNST2`/`CNST3`/`QURTR`/`THIRD`/`HALF`/`HUNDRD` are threaded in
//! from the precision-specific wrappers as native `f32`/`f64` literals
//! (parsed once, at that precision, by the Rust compiler) rather than
//! produced by a single generic `T::from(0.333_f64)`-style cast: three of
//! them (`0.3330`, `0.5630`, `1.010`, `1.050`) are not exactly representable
//! in binary, so casting a single `f64` literal down to `f32` would risk
//! double rounding disagreeing with gfortran's own direct `f32` literal
//! parse in the single-precision form - the same reasoning
//! [`crate::laed6`] applies to `eps`/`base`/`safmin`, extended here to
//! compile-time constants rather than `dlamch` outputs. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of `lasq4`
#[allow(clippy::too_many_arguments)]
pub fn slasq4(
    i0: i32,
    n0: i32,
    z: &FortranArray<f32>,
    pp: i32,
    n0in: i32,
    dmin: f32,
    dmin1: f32,
    dmin2: f32,
    dn: f32,
    dn1: f32,
    dn2: f32,
    tau: &mut f32,
    ttype: &mut i32,
    g: &mut f32,
) {
    lasq4(
        i0, n0, z, pp, n0in, dmin, dmin1, dmin2, dn, dn1, dn2, tau, ttype, g, 0.5630_f32,
        1.010_f32, 1.050_f32, 0.250_f32, 0.3330_f32, 0.50_f32, 100.0_f32,
    );
}

/// Real Double Precision implementation of `lasq4`
#[allow(clippy::too_many_arguments)]
pub fn dlasq4(
    i0: i32,
    n0: i32,
    z: &FortranArray<f64>,
    pp: i32,
    n0in: i32,
    dmin: f64,
    dmin1: f64,
    dmin2: f64,
    dn: f64,
    dn1: f64,
    dn2: f64,
    tau: &mut f64,
    ttype: &mut i32,
    g: &mut f64,
) {
    lasq4(
        i0, n0, z, pp, n0in, dmin, dmin1, dmin2, dn, dn1, dn2, tau, ttype, g, 0.5630_f64,
        1.010_f64, 1.050_f64, 0.250_f64, 0.3330_f64, 0.50_f64, 100.0_f64,
    );
}

#[allow(
    clippy::too_many_arguments,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::cognitive_complexity
)]
fn lasq4<T: Number + num_core::traits::Float>(
    i0: i32,
    n0: i32,
    z: &FortranArray<T>,
    pp: i32,
    n0in: i32,
    dmin: T,
    dmin1: T,
    dmin2: T,
    dn: T,
    dn1: T,
    dn2: T,
    tau: &mut T,
    ttype: &mut i32,
    g: &mut T,
    cnst1: T,
    cnst2: T,
    cnst3: T,
    qurtr: T,
    third: T,
    half: T,
    hundrd: T,
) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;

    // A negative DMIN forces the shift to take that absolute value; TTYPE
    // records the type of shift.
    if dmin <= zero {
        *tau = -dmin;
        *ttype = -1;
        return;
    }

    let nn = 4 * n0 + pp;
    let mut s = zero;

    if n0in == n0 {
        // No eigenvalues deflated.
        if dmin == dn || dmin == dn1 {
            let mut b1 = z[nn - 3].sqrt() * z[nn - 5].sqrt();
            let mut b2 = z[nn - 7].sqrt() * z[nn - 9].sqrt();
            let mut a2 = z[nn - 7] + z[nn - 5];

            if dmin == dn && dmin1 == dn1 {
                // Cases 2 and 3.
                let gap2 = dmin2 - a2 - dmin2 * qurtr;
                let gap1 = if gap2 > zero && gap2 > b2 {
                    a2 - dn - (b2 / gap2) * b2
                } else {
                    a2 - dn - (b1 + b2)
                };
                if gap1 > zero && gap1 > b1 {
                    s = (dn - (b1 / gap1) * b1).max(half * dmin);
                    *ttype = -2;
                } else {
                    s = zero;
                    if dn > b1 {
                        s = dn - b1;
                    }
                    if a2 > (b1 + b2) {
                        s = s.min(a2 - (b1 + b2));
                    }
                    s = s.max(third * dmin);
                    *ttype = -3;
                }
            } else {
                // Case 4.
                *ttype = -4;
                s = qurtr * dmin;
                let gam;
                let mut np;
                if dmin == dn {
                    gam = dn;
                    a2 = zero;
                    if z[nn - 5] > z[nn - 7] {
                        return;
                    }
                    b2 = z[nn - 5] / z[nn - 7];
                    np = nn - 9;
                } else {
                    np = nn - 2 * pp;
                    gam = dn1;
                    if z[np - 4] > z[np - 2] {
                        return;
                    }
                    a2 = z[np - 4] / z[np - 2];
                    if z[nn - 9] > z[nn - 11] {
                        return;
                    }
                    b2 = z[nn - 9] / z[nn - 11];
                    np = nn - 13;
                }

                // Approximate contribution to norm squared from i < nn-1.
                a2 += b2;
                let mut i4 = np;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == zero {
                        break;
                    }
                    b1 = b2;
                    if z[i4] > z[i4 - 2] {
                        return;
                    }
                    b2 *= z[i4] / z[i4 - 2];
                    a2 += b2;
                    if hundrd * b2.max(b1) < a2 || cnst1 < a2 {
                        break;
                    }
                    i4 -= 4;
                }
                a2 *= cnst3;

                // Rayleigh quotient residual bound.
                if a2 < cnst1 {
                    s = gam * (one - a2.sqrt()) / (one + a2);
                }
            }
        } else if dmin == dn2 {
            // Case 5.
            *ttype = -5;
            s = qurtr * dmin;

            // Contribution to norm squared from i > nn-2.
            let np = nn - 2 * pp;
            let b1 = z[np - 2];
            let mut b2 = z[np - 6];
            let gam = dn2;
            if z[np - 8] > b2 || z[np - 4] > b1 {
                return;
            }
            let mut a2 = (z[np - 8] / b2) * (one + z[np - 4] / b1);

            // Approximate contribution to norm squared from i < nn-2.
            if n0 - i0 > 2 {
                b2 = z[nn - 13] / z[nn - 15];
                a2 += b2;
                let mut i4 = nn - 17;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == zero {
                        break;
                    }
                    let b1 = b2;
                    if z[i4] > z[i4 - 2] {
                        return;
                    }
                    b2 *= z[i4] / z[i4 - 2];
                    a2 += b2;
                    if hundrd * b2.max(b1) < a2 || cnst1 < a2 {
                        break;
                    }
                    i4 -= 4;
                }
                a2 *= cnst3;
            }

            if a2 < cnst1 {
                s = gam * (one - a2.sqrt()) / (one + a2);
            }
        } else {
            // Case 6, no information to guide us.
            if *ttype == -6 {
                *g += third * (one - *g);
            } else if *ttype == -18 {
                *g = qurtr * third;
            } else {
                *g = qurtr;
            }
            s = *g * dmin;
            *ttype = -6;
        }
    } else if n0in == n0 + 1 {
        // One eigenvalue just deflated. Use DMIN1, DN1 for DMIN and DN.
        if dmin1 == dn1 && dmin2 == dn2 {
            // Cases 7 and 8.
            *ttype = -7;
            s = third * dmin1;
            if z[nn - 5] > z[nn - 7] {
                return;
            }
            let mut b1 = z[nn - 5] / z[nn - 7];
            let mut b2 = b1;
            if b2 != zero {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    let a2i = b1;
                    if z[i4] > z[i4 - 2] {
                        return;
                    }
                    b1 *= z[i4] / z[i4 - 2];
                    b2 += b1;
                    if hundrd * b1.max(a2i) < b2 {
                        break;
                    }
                    i4 -= 4;
                }
            }
            b2 = (cnst3 * b2).sqrt();
            let a2 = dmin1 / (one + b2 * b2);
            let gap2 = half * dmin2 - a2;
            if gap2 > zero && gap2 > b2 * a2 {
                s = s.max(a2 * (one - cnst2 * a2 * (b2 / gap2) * b2));
            } else {
                s = s.max(a2 * (one - cnst2 * b2));
                *ttype = -8;
            }
        } else {
            // Case 9.
            s = qurtr * dmin1;
            if dmin1 == dn1 {
                s = half * dmin1;
            }
            *ttype = -9;
        }
    } else if n0in == n0 + 2 {
        // Two eigenvalues deflated. Use DMIN2, DN2 for DMIN and DN.
        // Cases 10 and 11.
        if dmin2 == dn2 && two * z[nn - 5] < z[nn - 7] {
            *ttype = -10;
            s = third * dmin2;
            if z[nn - 5] > z[nn - 7] {
                return;
            }
            let mut b1 = z[nn - 5] / z[nn - 7];
            let mut b2 = b1;
            if b2 != zero {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    if z[i4] > z[i4 - 2] {
                        return;
                    }
                    b1 *= z[i4] / z[i4 - 2];
                    b2 += b1;
                    if hundrd * b1 < b2 {
                        break;
                    }
                    i4 -= 4;
                }
            }
            b2 = (cnst3 * b2).sqrt();
            let a2 = dmin2 / (one + b2 * b2);
            let gap2 = z[nn - 7] + z[nn - 9] - z[nn - 11].sqrt() * z[nn - 9].sqrt() - a2;
            if gap2 > zero && gap2 > b2 * a2 {
                s = s.max(a2 * (one - cnst2 * a2 * (b2 / gap2) * b2));
            } else {
                s = s.max(a2 * (one - cnst2 * b2));
            }
        } else {
            s = qurtr * dmin2;
            *ttype = -11;
        }
    } else if n0in > n0 + 2 {
        // Case 12, more than two eigenvalues deflated. No information.
        s = zero;
        *ttype = -12;
    }

    *tau = s;
}
