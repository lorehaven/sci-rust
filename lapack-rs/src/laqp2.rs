//! Computes a QR factorization with column pivoting of the trailing rows of a
//! matrix, unblocked (`slaqp2`, `dlaqp2`, `claqp2`, `zlaqp2`).
//!
//! # Purpose
//! `laqp2` factors `A(offset+1:m, :)` with column pivoting based on the
//! partial column norms `vn1`/`vn2`; it is the unblocked kernel of
//! [`crate::geqp3`].
//!
//! # Arguments
//! - `m`, `n`, `offset`: The matrix is `m`-by-`n` and the first `offset` rows
//!   are already factored.
//! - `a`, `lda`: The matrix, overwritten with `R` and the reflectors.
//! - `jpvt`: `[in,out]` the column permutation.
//! - `tau`: `[out]` the reflector scalar factors.
//! - `vn1`, `vn2`: `[in,out]` the partial and the exact column norms.
//! - `work`: Workspace of `n` entries.

#![allow(
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unnecessary_wraps
)]

use fortran_array::prelude::*;
use num_core::Float;
use num_core::complex::Complex;

use crate::error::Result;
use crate::helpers::jacobi::Ops;
use crate::helpers::qp3::{Qp3, laqp2 as laqp2_kernel};

fn laqp2<T: Qp3>(
    m: i32,
    n: i32,
    offset: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    jpvt: &mut FortranArray<i32>,
    tau: &mut FortranArray<T>,
    vn1: &mut FortranArray<T::Real>,
    vn2: &mut FortranArray<T::Real>,
    work: &mut FortranArray<T>,
) -> Result<()>
where
    T::Real: Ops,
{
    let tol3z = <T::Real as Ops>::eps().sqrt();
    laqp2_kernel(
        m,
        n,
        offset,
        a.get_data_mut(),
        lda,
        jpvt.get_data_mut(),
        tau.get_data_mut(),
        vn1.get_data_mut(),
        vn2.get_data_mut(),
        work.get_data_mut(),
        tol3z,
    );
    Ok(())
}

macro_rules! laqp2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Never fails; the reference validates nothing.
        pub fn $name(
            m: i32,
            n: i32,
            offset: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            jpvt: &mut FortranArray<i32>,
            tau: &mut FortranArray<$t>,
            vn1: &mut FortranArray<$r>,
            vn2: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            laqp2(m, n, offset, a, lda, jpvt, tau, vn1, vn2, work)
        }
    };
}

laqp2_wrapper!(
    /// Real Single Precision implementation of laqp2
    slaqp2,
    f32,
    f32
);
laqp2_wrapper!(
    /// Real Double Precision implementation of laqp2
    dlaqp2,
    f64,
    f64
);
laqp2_wrapper!(
    /// Complex Single Precision implementation of laqp2
    claqp2,
    Complex<f32>,
    f32
);
laqp2_wrapper!(
    /// Complex Double Precision implementation of laqp2
    zlaqp2,
    Complex<f64>,
    f64
);
