//! Absolute value of a complex number, as the 1-norm of its components.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `cabs1` computes
//!
//! ```text
//! |Re(z)| + |Im(z)|
//! ```
//!
//! This is the 1-norm of `z` viewed as a pair, **not** the modulus
//! `sqrt(Re² + Im²)`. It is the magnitude the Level-1 BLAS uses wherever it
//! needs a cheap size for a complex value.
//!
//! # Arguments
//! - `z`: The complex value.
//!
//! # Note
//! This function is part of the BLAS library.

use crate::helpers::abs1::Abs1;

/// Complex Single Precision implementation of cabs1
#[must_use]
pub fn scabs1(z: num::complex::Complex<f32>) -> f32 {
    z.abs1()
}

/// Complex Double Precision implementation of cabs1
#[must_use]
pub fn dcabs1(z: num::complex::Complex<f64>) -> f64 {
    z.abs1()
}
