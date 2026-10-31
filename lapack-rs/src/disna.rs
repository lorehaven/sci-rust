//! Reciprocal condition numbers of eigenvectors or singular vectors: `disna`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the reciprocal condition numbers of the eigenvectors of a
//! symmetric/Hermitian matrix, or of the left or right singular vectors of a
//! general `m`-by-`n` matrix, from the eigenvalues or singular values `d`.
//!
//! # Arguments
//! - `job`, `m`, `n`: What to compute and the matrix shape.
//! - `d`: The eigenvalues or singular values, monotone.
//! - `sep`: `[out]` the reciprocal condition numbers.
//!
//! # Errors
//! `m` (2) and `d` not monotone (4).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::DisnaJob;

macro_rules! disna_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: DisnaJob, m: i32, n: i32, d: &FortranArray<$t>, sep: &mut FortranArray<$t>,
        ) -> Result<()> {
            let eigen = job == DisnaJob::Eigen;
            let left = job == DisnaJob::Left;
            let right = job == DisnaJob::Right;
            let sing = left || right;
            let k = if eigen { m } else { m.min(n) };
            let (dd, ss) = (d.get_data(), sep.get_data_mut());
            let (mut incr, mut decr) = (true, true);
            if m < 0 {
                return Err(LapackError::invalid_argument(2, "M must be non-negative"));
            } else if k < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            }
            let ku = k as usize;
            for i in 1..ku {
                if incr {
                    incr = incr && dd[i - 1] <= dd[i];
                }
                if decr {
                    decr = decr && dd[i - 1] >= dd[i];
                }
            }
            let zero: $t = 0.0;
            if sing && ku > 0 {
                if incr {
                    incr = incr && zero <= dd[0];
                }
                if decr {
                    decr = decr && dd[ku - 1] >= zero;
                }
            }
            if !(incr || decr) {
                return Err(LapackError::invalid_argument(4, "D must be monotone"));
            }
            if ku == 0 {
                return Ok(());
            }
            if ku == 1 {
                ss[0] = $lamch(MachineParam::OverflowThreshold);
            } else {
                let mut oldgap = (dd[1] - dd[0]).abs();
                ss[0] = oldgap;
                for i in 2..ku {
                    let newgap = (dd[i] - dd[i - 1]).abs();
                    ss[i - 1] = if newgap < oldgap { newgap } else { oldgap };
                    oldgap = newgap;
                }
                ss[ku - 1] = oldgap;
            }
            if sing && ((left && m > n) || (right && m < n)) {
                if incr {
                    ss[0] = if dd[0] < ss[0] { dd[0] } else { ss[0] };
                }
                if decr {
                    ss[ku - 1] = if dd[ku - 1] < ss[ku - 1] { dd[ku - 1] } else { ss[ku - 1] };
                }
            }
            let eps = $lamch(MachineParam::Eps);
            let safmin = $lamch(MachineParam::SafeMin);
            let (a1, a2) = (dd[0].abs(), dd[ku - 1].abs());
            let anorm = if a2 > a1 { a2 } else { a1 };
            let thresh = if anorm == zero {
                eps
            } else {
                let t = eps * anorm;
                if safmin > t { safmin } else { t }
            };
            for v in &mut ss[..ku] {
                if thresh > *v {
                    *v = thresh;
                }
            }
            Ok(())
        }
    };
}

disna_wrapper!(
    /// Real Single Precision implementation of `disna`
    sdisna,
    f32,
    slamch
);
disna_wrapper!(
    /// Real Double Precision implementation of `disna`
    ddisna,
    f64,
    dlamch
);
