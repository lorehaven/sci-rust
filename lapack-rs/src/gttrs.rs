//! Solves a tridiagonal system with an LU-factored matrix (`sgttrs`,
//! `dgttrs`, `cgttrs`, `zgttrs`, and the kernel `gtts2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gttrs` solves `A·X = B`, `Aᵀ·X = B` or `Aᴴ·X = B` using the factorization
//! computed by [`crate::gttrf`].
//!
//! # Arguments
//! - `trans`, `n`, `nrhs`, `dl`, `d`, `du`, `du2`, `ipiv`: The system and its
//!   factors; `b`, `ldb`: the right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3) and `ldb` (10).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::unnecessary_cast,
    clippy::assign_op_pattern,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unnecessary_operation,
    clippy::redundant_closure_call,
    clippy::type_complexity,
    clippy::manual_memcpy,
    clippy::zero_prefixed_literal
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::Trans;

macro_rules! gttrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $complex:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, nrhs: i32, dl: &FortranArray<$t>, d: &FortranArray<$t>, du: &FortranArray<$t>,
            du2: &FortranArray<$t>, ipiv: &FortranArray<i32>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            }
            if nrhs < 0 {
                return Err(LapackError::invalid_argument(3, "NRHS must be non-negative"));
            }
            if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(10, "LDB must be at least max(1, N)"));
            }
            if n == 0 || nrhs == 0 {
                return Ok(());
            }
            let itrans = itrans(trans, $complex);
            gtts2(itrans, n as usize, nrhs as usize, dl.get_data(), d.get_data(), du.get_data(), du2.get_data(), ipiv.get_data(), b.get_data_mut(), ldb as usize);
            Ok(())
        }
    };
}

gttrs_wrapper!(
    /// Real Single Precision implementation of gttrs
    sgttrs,
    f32,
    false
);
gttrs_wrapper!(
    /// Real Double Precision implementation of gttrs
    dgttrs,
    f64,
    false
);
gttrs_wrapper!(
    /// Complex Single Precision implementation of gttrs
    cgttrs,
    Complex<f32>,
    true
);
gttrs_wrapper!(
    /// Complex Double Precision implementation of gttrs
    zgttrs,
    Complex<f64>,
    true
);

/// The reference's `ITRANS`: 0 = none, 1 = transpose, 2 = conjugate transpose
/// (complex only).
pub(crate) const fn itrans(trans: Trans, complex: bool) -> i32 {
    match trans {
        Trans::NoTranspose => 0,
        Trans::Transpose => 1,
        Trans::ConjugateTranspose => {
            if complex {
                2
            } else {
                1
            }
        }
    }
}

/// The solve for each right hand side (`itrans`: 0 = none, 1 = transpose,
/// anything else = conjugate transpose); the multiple- and single-column forms of the
/// reference perform the same arithmetic, so one loop serves both.
pub(crate) fn gtts2<T: Scalar + Number>(
    itrans: i32,
    n: usize,
    nrhs: usize,
    dl: &[T],
    d: &[T],
    du: &[T],
    du2: &[T],
    ipiv: &[i32],
    b: &mut [T],
    ldb: usize,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let cj = |z: T| if itrans == 1 { z } else { z.conjugate() };
    for j in 0..nrhs {
        let col = &mut b[j * ldb..j * ldb + n];
        if itrans == 0 {
            for i in 0..n - 1 {
                if ipiv[i] as usize == i + 1 {
                    col[i + 1] = col[i + 1] - dl[i] * col[i];
                } else {
                    let temp = col[i];
                    col[i] = col[i + 1];
                    col[i + 1] = temp - dl[i] * col[i];
                }
            }
            col[n - 1] = col[n - 1].fortran_div(d[n - 1]);
            if n > 1 {
                col[n - 2] = (col[n - 2] - du[n - 2] * col[n - 1]).fortran_div(d[n - 2]);
            }
            for i in (0..n.saturating_sub(2)).rev() {
                col[i] = (col[i] - du[i] * col[i + 1] - du2[i] * col[i + 2]).fortran_div(d[i]);
            }
        } else {
            col[0] = col[0].fortran_div(cj(d[0]));
            if n > 1 {
                col[1] = (col[1] - cj(du[0]) * col[0]).fortran_div(cj(d[1]));
            }
            for i in 2..n {
                col[i] = (col[i] - cj(du[i - 1]) * col[i - 1] - cj(du2[i - 2]) * col[i - 2])
                    .fortran_div(cj(d[i]));
            }
            for i in (0..n - 1).rev() {
                if ipiv[i] as usize == i + 1 {
                    col[i] = col[i] - cj(dl[i]) * col[i + 1];
                } else {
                    let temp = col[i + 1];
                    col[i + 1] = col[i] - cj(dl[i]) * temp;
                    col[i] = temp;
                }
            }
        }
    }
}
