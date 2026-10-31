//! Computes a component-wise relative backward error.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `la_lin_berr` computes the component-wise relative backward error
//!
//! ```text
//! max(i) ( |res(i)| / (|op(A_s)|*|y| + |b_s|)(i) )
//! ```
//!
//! for each right-hand side, from an already-computed residual matrix
//! `res` and denominator matrix `ayb` (both produced during iterative
//! refinement; see `*la_gerfsx_extended`, not yet implemented in this
//! crate).
//!
//! # Arguments
//! - `n`: The order of the matrix `A`. `n >= 0`.
//! - `nz`: `(nz + 1) * safmin` is added to the numerator to guard against
//!   spuriously zero residuals; the caller's default is `n`.
//! - `nrhs`: The number of right-hand sides (columns of `res`/`ayb`, and
//!   the length of `berr`). `nrhs >= 0`.
//! - `res`: The `n`-by-`nrhs` residual matrix, `R` above.
//! - `ayb`: The `n`-by-`nrhs` denominator matrix, `|op(A_s)|*|y| + |b_s|`
//!   above.
//! - `berr`: On exit, the length-`nrhs` component-wise relative backward
//!   error.
//!
//! # Note
//! Neither `res`/`ayb` array carries a leading dimension parameter of its
//! own in the reference - both are declared exactly `(N, NRHS)`, so column
//! `j` occupies `data[j*n..][..n]` with no padding, unlike most of this
//! crate's other 2-D array routines (which take an explicit `LDA`). The
//! complex forms use `CABS1` (`|Re| + |Im|`, [`crate::blas::cabs1`]) rather
//! than the true Euclidean magnitude for `|res(i,j)|` - reproduced as
//! given, since it is cheaper and the reference itself only ever wants an
//! error *bound*, not the exact norm. This function is part of the LAPACK
//! library.

use fortran_array::prelude::*;

use crate::blas::cabs1::{dcabs1, scabs1};
use crate::lamch::{MachineParam, dlamch, slamch};

/// Real Single Precision implementation of `la_lin_berr`
pub fn sla_lin_berr(
    n: i32,
    nz: i32,
    nrhs: i32,
    res: &FortranArray<f32>,
    ayb: &FortranArray<f32>,
    berr: &mut FortranArray<f32>,
) {
    let safmin = slamch(MachineParam::SafeMin);
    let nu = usize::try_from(n).unwrap_or(0);
    let res_data = res.get_data();
    lin_berr(n, nz, nrhs, safmin, ayb, berr, |i, j| {
        res_data[j * nu + i].abs()
    });
}

/// Real Double Precision implementation of `la_lin_berr`
pub fn dla_lin_berr(
    n: i32,
    nz: i32,
    nrhs: i32,
    res: &FortranArray<f64>,
    ayb: &FortranArray<f64>,
    berr: &mut FortranArray<f64>,
) {
    let safmin = dlamch(MachineParam::SafeMin);
    let nu = usize::try_from(n).unwrap_or(0);
    let res_data = res.get_data();
    lin_berr(n, nz, nrhs, safmin, ayb, berr, |i, j| {
        res_data[j * nu + i].abs()
    });
}

/// Complex Single Precision implementation of `la_lin_berr`
pub fn cla_lin_berr(
    n: i32,
    nz: i32,
    nrhs: i32,
    res: &FortranArray<num_core::complex::Complex<f32>>,
    ayb: &FortranArray<f32>,
    berr: &mut FortranArray<f32>,
) {
    let safmin = slamch(MachineParam::SafeMin);
    let nu = usize::try_from(n).unwrap_or(0);
    let res_data = res.get_data();
    lin_berr(n, nz, nrhs, safmin, ayb, berr, |i, j| {
        scabs1(res_data[j * nu + i])
    });
}

/// Complex Double Precision implementation of `la_lin_berr`
pub fn zla_lin_berr(
    n: i32,
    nz: i32,
    nrhs: i32,
    res: &FortranArray<num_core::complex::Complex<f64>>,
    ayb: &FortranArray<f64>,
    berr: &mut FortranArray<f64>,
) {
    let safmin = dlamch(MachineParam::SafeMin);
    let nu = usize::try_from(n).unwrap_or(0);
    let res_data = res.get_data();
    lin_berr(n, nz, nrhs, safmin, ayb, berr, |i, j| {
        dcabs1(res_data[j * nu + i])
    });
}

#[allow(clippy::float_cmp)]
fn lin_berr<F: Number + num_core::traits::Float>(
    n: i32,
    nz: i32,
    nrhs: i32,
    safmin: F,
    ayb: &FortranArray<F>,
    berr: &mut FortranArray<F>,
    res_abs: impl Fn(usize, usize) -> F,
) {
    let nu = usize::try_from(n).unwrap_or(0);
    let nrhsu = usize::try_from(nrhs).unwrap_or(0);
    // SAFE1 = (NZ+1) * SLAMCH('Safe minimum').
    let safe1 = (F::from(nz).unwrap_or_else(F::zero) + F::one()) * safmin;

    let ayb_data = ayb.get_data();
    let berr_data = berr.get_data_mut();
    for j in 0..nrhsu {
        let mut b = F::zero();
        for i in 0..nu {
            let ay = ayb_data[j * nu + i];
            if ay != F::zero() {
                let tmp = (safe1 + res_abs(i, j)) / ay;
                b = b.max(tmp);
            }
            // If ayb is exactly 0 (as computed by *la_*amv), the true
            // residual must also be exactly 0.
        }
        berr_data[j] = b;
    }
}
