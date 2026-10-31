//! Eigenproblem of a symmetric positive definite tridiagonal matrix: `pteqr`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes all eigenvalues and optionally eigenvectors of a symmetric
//! positive definite tridiagonal matrix by first factoring it with `pttrf`
//! (`T = L·D·Lᵀ`, then the bidiagonal `B = L·D^(1/2)`) and finding the
//! singular values of `B` with `bdsqr`.
//!
//! # Arguments
//! - `compz`: [`Compz::NoVectors`], [`Compz::Update`] (start from the `z`
//!   supplied) or [`Compz::Identity`].
//! - `n`, `d`, `e`: The matrix; `d` returns the eigenvalues, descending
//!   order as `bdsqr` leaves the squares of the singular values.
//! - `z`, `ldz`: The eigenvectors (complex for `cpteqr`/`zpteqr`).
//! - `work`: `4n - 4` real entries.
//!
//! # Errors
//! `compz` (1), `n` (2), `ldz` (6).
//!
//! # Returns
//! `Ok(info)`: `1..=n` for a matrix that is not positive definite, `n + i`
//! if `bdsqr` did not converge.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    clippy::missing_panics_doc,
    clippy::manual_midpoint,
    clippy::option_as_ref_deref
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::bdsqr::{cbdsqr, dbdsqr, sbdsqr, zbdsqr};
use crate::error::{LapackError, Result};
use crate::options::{Compz, Uplo};
use crate::pttrf::{dpttrf, spttrf};

macro_rules! pteqr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $pttrf:ident, $bdsqr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            compz: Compz, n: i32, d: &mut FortranArray<$r>, e: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>, ldz: i32, work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let icompz = compz != Compz::NoVectors;
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if ldz < 1 || (icompz && ldz < 1.max(n)) {
                return Err(LapackError::invalid_argument(6, "LDZ is too small"));
            }
            if n == 0 {
                return Ok(0);
            }
            let one = <$t as Scalar>::from_real(1.0);
            if n == 1 {
                if icompz {
                    z.get_data_mut()[0] = one;
                }
                return Ok(0);
            }
            let nu = n as usize;
            if compz == Compz::Identity {
                let ld = ldz as usize;
                for j in 0..nu {
                    for i in 0..nu {
                        z.get_data_mut()[i + j * ld] = if i == j { one } else { <$t as Scalar>::from_real(0.0) };
                    }
                }
            }
            let info = $pttrf(n, d, e)?;
            if info != 0 {
                return Ok(info);
            }
            for v in &mut d.get_data_mut()[..nu] {
                *v = v.sqrt();
            }
            for i in 0..nu - 1 {
                let di = d.get_data()[i];
                e.get_data_mut()[i] = e.get_data()[i] * di;
            }
            let nru = if icompz { n } else { 0 };
            let mut vt = FortranArray::new(&[<$t as Scalar>::from_real(0.0)], &[1]);
            let mut c = FortranArray::new(&[<$t as Scalar>::from_real(0.0)], &[1]);
            let info = $bdsqr(Uplo::Lower, n, 0, nru, 0, d, e, &mut vt, 1, z, ldz, &mut c, 1, work)?;
            if info == 0 {
                for v in &mut d.get_data_mut()[..nu] {
                    *v = *v * *v;
                }
                Ok(0)
            } else {
                Ok(n + info)
            }
        }
    };
}

pteqr_wrapper!(
    /// Real Single Precision implementation of `pteqr`
    spteqr,
    f32,
    f32,
    spttrf,
    sbdsqr
);
pteqr_wrapper!(
    /// Real Double Precision implementation of `pteqr`
    dpteqr,
    f64,
    f64,
    dpttrf,
    dbdsqr
);
pteqr_wrapper!(
    /// Complex Single Precision implementation of `pteqr`
    cpteqr,
    Complex<f32>,
    f32,
    spttrf,
    cbdsqr
);
pteqr_wrapper!(
    /// Complex Double Precision implementation of `pteqr`
    zpteqr,
    Complex<f64>,
    f64,
    dpttrf,
    zbdsqr
);
