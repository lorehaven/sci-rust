//! Precision conversions of matrices (`lag2s`, `lag2d`, `lag2c`, `lag2z`,
//! `lat2s`, `lat2c`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `dlag2s` / `zlag2c` round a double precision (complex) matrix to single
//! precision, returning `info = 1` (and leaving the rest of `sa` unconverted)
//! if an entry exceeds the single precision overflow threshold; `slag2d` /
//! `clag2z` widen exactly. `dlat2s` / `zlat2c` do the same for one triangle
//! of a square matrix. The reference `dlat2s` / `zlat2c` do not set `info` on
//! success, so these return `0` there.
//!
//! # Errors
//! The reference routines validate nothing; neither do these.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::lamch::{MachineParam, slamch};
use crate::options::Uplo;

fn rmax() -> f64 {
    f64::from(slamch(MachineParam::OverflowThreshold))
}

/// Rounds a double precision matrix to single precision; returns `info`.
pub fn dlag2s(
    m: i32,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    sa: &mut FortranArray<f32>,
    ldsa: i32,
) -> i32 {
    let rmax = rmax();
    let (lda, ldsa) = (lda.max(1) as usize, ldsa.max(1) as usize);
    for j in 0..n.max(0) as usize {
        for i in 0..m.max(0) as usize {
            let v = a.get_data()[i + j * lda];
            if v < -rmax || v > rmax {
                return 1;
            }
            sa.get_data_mut()[i + j * ldsa] = v as f32;
        }
    }
    0
}

/// Widens a single precision matrix to double precision; returns `info` (`0`).
pub fn slag2d(
    m: i32,
    n: i32,
    sa: &FortranArray<f32>,
    ldsa: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
) -> i32 {
    let (lda, ldsa) = (lda.max(1) as usize, ldsa.max(1) as usize);
    for j in 0..n.max(0) as usize {
        for i in 0..m.max(0) as usize {
            a.get_data_mut()[i + j * lda] = f64::from(sa.get_data()[i + j * ldsa]);
        }
    }
    0
}

/// Rounds a complex double matrix to complex single precision; returns `info`.
pub fn zlag2c(
    m: i32,
    n: i32,
    a: &FortranArray<Complex<f64>>,
    lda: i32,
    sa: &mut FortranArray<Complex<f32>>,
    ldsa: i32,
) -> i32 {
    let rmax = rmax();
    let (lda, ldsa) = (lda.max(1) as usize, ldsa.max(1) as usize);
    for j in 0..n.max(0) as usize {
        for i in 0..m.max(0) as usize {
            let v = a.get_data()[i + j * lda];
            if v.re < -rmax || v.re > rmax || v.im < -rmax || v.im > rmax {
                return 1;
            }
            sa.get_data_mut()[i + j * ldsa] = Complex::new(v.re as f32, v.im as f32);
        }
    }
    0
}

/// Widens a complex single matrix to complex double precision; returns `info` (`0`).
pub fn clag2z(
    m: i32,
    n: i32,
    sa: &FortranArray<Complex<f32>>,
    ldsa: i32,
    a: &mut FortranArray<Complex<f64>>,
    lda: i32,
) -> i32 {
    let (lda, ldsa) = (lda.max(1) as usize, ldsa.max(1) as usize);
    for j in 0..n.max(0) as usize {
        for i in 0..m.max(0) as usize {
            let v = sa.get_data()[i + j * ldsa];
            a.get_data_mut()[i + j * lda] = Complex::new(f64::from(v.re), f64::from(v.im));
        }
    }
    0
}

/// Rounds one triangle of a double precision matrix to single precision; returns `info`.
pub fn dlat2s(
    uplo: Uplo,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    sa: &mut FortranArray<f32>,
    ldsa: i32,
) -> i32 {
    let rmax = rmax();
    let (lda, ldsa) = (lda.max(1) as usize, ldsa.max(1) as usize);
    let nu = n.max(0) as usize;
    for j in 0..nu {
        let (lo, hi) = if uplo == Uplo::Upper {
            (0, j)
        } else {
            (j, nu - 1)
        };
        for i in lo..=hi {
            let v = a.get_data()[i + j * lda];
            if v < -rmax || v > rmax {
                return 1;
            }
            sa.get_data_mut()[i + j * ldsa] = v as f32;
        }
    }
    0
}

/// Rounds one triangle of a complex double matrix to complex single precision; returns `info`.
pub fn zlat2c(
    uplo: Uplo,
    n: i32,
    a: &FortranArray<Complex<f64>>,
    lda: i32,
    sa: &mut FortranArray<Complex<f32>>,
    ldsa: i32,
) -> i32 {
    let rmax = rmax();
    let (lda, ldsa) = (lda.max(1) as usize, ldsa.max(1) as usize);
    let nu = n.max(0) as usize;
    for j in 0..nu {
        let (lo, hi) = if uplo == Uplo::Upper {
            (0, j)
        } else {
            (j, nu - 1)
        };
        for i in lo..=hi {
            let v = a.get_data()[i + j * lda];
            if v.re < -rmax || v.re > rmax || v.im < -rmax || v.im > rmax {
                return 1;
            }
            sa.get_data_mut()[i + j * ldsa] = Complex::new(v.re as f32, v.im as f32);
        }
    }
    0
}
