//! Computes a scalar multiple of the first column of `(H - s1*I)*(H - s2*I)`
//! for a small `H`, to start an implicit-shift QR bulge.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Given a 2-by-2 or 3-by-3 matrix `H`, `laqr1` sets `v` to a scalar
//! multiple of the first column of
//!
//! ```text
//! K = (H - s1*I)*(H - s2*I)
//! ```
//!
//! scaling to avoid overflow and most underflow. Used to seed a double
//! (or, for the complex forms, single) implicit-shift bulge in the QR
//! eigenvalue algorithm.
//!
//! The real forms ([`slaqr1`]/[`dlaqr1`]) take the shift pair as four
//! separate reals `sr1 + i*si1`, `sr2 + i*si2`, assuming either
//! `sr1 = sr2, si1 = -si2` (a real matrix's genuine complex-conjugate
//! shift pair) or `si1 = si2 = 0` (two real shifts) - and exploit that
//! assumption to compute `K`'s first column without ever forming a
//! complex product, which is why their signature doesn't just take two
//! complex shifts the way the complex forms
//! ([`claqr1`]/[`zlaqr1`]) do.
//!
//! # Arguments
//! - `n`: The order of `H`; must be `2` or `3` (anything else is a no-op).
//! - `h`: The `n`-by-`n` matrix `H`.
//! - `ldh`: Leading dimension of `H`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `sr1`, `si1`, `sr2`, `si2` (real forms) / `s1`, `s2` (complex forms):
//!   The shifts in `K`, above.
//! - `v`: On exit, the length-`n` result (untouched if `n` wasn't `2` or
//!   `3`).
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;
use num_core::complex::Complex;

/// Real Single Precision implementation of `laqr1`
#[allow(clippy::too_many_arguments)]
pub fn slaqr1(
    n: i32,
    h: &FortranArray<f32>,
    ldh: i32,
    sr1: f32,
    si1: f32,
    sr2: f32,
    si2: f32,
    v: &mut FortranArray<f32>,
) {
    let _ = ldh;
    laqr1_real(n, h, sr1, si1, sr2, si2, v);
}

/// Real Double Precision implementation of `laqr1`
#[allow(clippy::too_many_arguments)]
pub fn dlaqr1(
    n: i32,
    h: &FortranArray<f64>,
    ldh: i32,
    sr1: f64,
    si1: f64,
    sr2: f64,
    si2: f64,
    v: &mut FortranArray<f64>,
) {
    let _ = ldh;
    laqr1_real(n, h, sr1, si1, sr2, si2, v);
}

/// Complex Single Precision implementation of `laqr1`
pub fn claqr1(
    n: i32,
    h: &FortranArray<Complex<f32>>,
    ldh: i32,
    s1: Complex<f32>,
    s2: Complex<f32>,
    v: &mut FortranArray<Complex<f32>>,
) {
    let _ = ldh;
    laqr1_complex(n, h, s1, s2, v);
}

/// Complex Double Precision implementation of `laqr1`
pub fn zlaqr1(
    n: i32,
    h: &FortranArray<Complex<f64>>,
    ldh: i32,
    s1: Complex<f64>,
    s2: Complex<f64>,
    v: &mut FortranArray<Complex<f64>>,
) {
    let _ = ldh;
    laqr1_complex(n, h, s1, s2, v);
}

#[allow(clippy::float_cmp, clippy::too_many_arguments)]
fn laqr1_real<T: Number + num_core::traits::Float>(
    n: i32,
    h: &FortranArray<T>,
    sr1: T,
    si1: T,
    sr2: T,
    si2: T,
    v: &mut FortranArray<T>,
) {
    let zero = T::zero();
    if n != 2 && n != 3 {
        return;
    }

    if n == 2 {
        let s = (h[(1_i32, 1_i32)] - sr2).abs() + si2.abs() + h[(2_i32, 1_i32)].abs();
        if s == zero {
            v[1_i32] = zero;
            v[2_i32] = zero;
        } else {
            let h21s = h[(2_i32, 1_i32)] / s;
            v[1_i32] = h21s * h[(1_i32, 2_i32)]
                + (h[(1_i32, 1_i32)] - sr1) * ((h[(1_i32, 1_i32)] - sr2) / s)
                - si1 * (si2 / s);
            v[2_i32] = h21s * (h[(1_i32, 1_i32)] + h[(2_i32, 2_i32)] - sr1 - sr2);
        }
    } else {
        let s = (h[(1_i32, 1_i32)] - sr2).abs()
            + si2.abs()
            + h[(2_i32, 1_i32)].abs()
            + h[(3_i32, 1_i32)].abs();
        if s == zero {
            v[1_i32] = zero;
            v[2_i32] = zero;
            v[3_i32] = zero;
        } else {
            let h21s = h[(2_i32, 1_i32)] / s;
            let h31s = h[(3_i32, 1_i32)] / s;
            v[1_i32] = (h[(1_i32, 1_i32)] - sr1) * ((h[(1_i32, 1_i32)] - sr2) / s)
                - si1 * (si2 / s)
                + h[(1_i32, 2_i32)] * h21s
                + h[(1_i32, 3_i32)] * h31s;
            v[2_i32] = h21s * (h[(1_i32, 1_i32)] + h[(2_i32, 2_i32)] - sr1 - sr2)
                + h[(2_i32, 3_i32)] * h31s;
            v[3_i32] = h31s * (h[(1_i32, 1_i32)] + h[(3_i32, 3_i32)] - sr1 - sr2)
                + h21s * h[(3_i32, 2_i32)];
        }
    }
}

#[allow(clippy::float_cmp)]
fn laqr1_complex<T: Scalar<Real = R> + Number, R: RealScalar>(
    n: i32,
    h: &FortranArray<T>,
    s1: T,
    s2: T,
    v: &mut FortranArray<T>,
) {
    let zero = T::zero();
    let rzero = R::zero();
    if n != 2 && n != 3 {
        return;
    }

    if n == 2 {
        let s = (h[(1_i32, 1_i32)] - s2).abs1() + h[(2_i32, 1_i32)].abs1();
        if s == rzero {
            v[1_i32] = zero;
            v[2_i32] = zero;
        } else {
            let sd = T::from_real(s);
            let h21s = h[(2_i32, 1_i32)].fortran_div(sd);
            v[1_i32] = h21s * h[(1_i32, 2_i32)]
                + (h[(1_i32, 1_i32)] - s1) * (h[(1_i32, 1_i32)] - s2).fortran_div(sd);
            v[2_i32] = h21s * (h[(1_i32, 1_i32)] + h[(2_i32, 2_i32)] - s1 - s2);
        }
    } else {
        let s =
            (h[(1_i32, 1_i32)] - s2).abs1() + h[(2_i32, 1_i32)].abs1() + h[(3_i32, 1_i32)].abs1();
        if s == rzero {
            v[1_i32] = zero;
            v[2_i32] = zero;
            v[3_i32] = zero;
        } else {
            let sd = T::from_real(s);
            let h21s = h[(2_i32, 1_i32)].fortran_div(sd);
            let h31s = h[(3_i32, 1_i32)].fortran_div(sd);
            v[1_i32] = (h[(1_i32, 1_i32)] - s1) * (h[(1_i32, 1_i32)] - s2).fortran_div(sd)
                + h[(1_i32, 2_i32)] * h21s
                + h[(1_i32, 3_i32)] * h31s;
            v[2_i32] =
                h21s * (h[(1_i32, 1_i32)] + h[(2_i32, 2_i32)] - s1 - s2) + h[(2_i32, 3_i32)] * h31s;
            v[3_i32] =
                h31s * (h[(1_i32, 1_i32)] + h[(3_i32, 3_i32)] - s1 - s2) + h21s * h[(3_i32, 2_i32)];
        }
    }
}
