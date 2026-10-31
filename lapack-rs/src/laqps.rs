//! Computes a step of QR factorization with column pivoting of a matrix using
//! BLAS level 3 (`slaqps`, `dlaqps`, `claqps`, `zlaqps`).
//!
//! # Purpose
//! `laqps` factors up to `nb` columns of `A(offset+1:m, :)` with column
//! pivoting and updates the rest of the matrix with a block update; it is the
//! blocked kernel of [`crate::geqp3`].
//!
//! # Arguments
//! - `m`, `n`, `offset`, `nb`: Dimensions, rows already factored, and the
//!   number of columns to factor at most.
//! - `a`, `lda`, `jpvt`, `tau`, `vn1`, `vn2`: As for [`crate::laqp2`].
//! - `auxv`: Workspace of `nb` entries.
//! - `f`, `ldf`: `n`-by-`nb` workspace.
//!
//! # Returns
//! `Ok(kb)`: the number of columns actually factored.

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
use crate::helpers::qp3::{Qp3, laqps as laqps_kernel};

fn laqps<T: Qp3>(
    m: i32,
    n: i32,
    offset: i32,
    nb: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    jpvt: &mut FortranArray<i32>,
    tau: &mut FortranArray<T>,
    vn1: &mut FortranArray<T::Real>,
    vn2: &mut FortranArray<T::Real>,
    auxv: &mut FortranArray<T>,
    f: &mut FortranArray<T>,
    ldf: i32,
) -> Result<i32>
where
    T::Real: Ops,
{
    let tol3z = <T::Real as Ops>::eps().sqrt();
    Ok(laqps_kernel(
        m,
        n,
        offset,
        nb,
        a.get_data_mut(),
        lda,
        jpvt.get_data_mut(),
        tau.get_data_mut(),
        vn1.get_data_mut(),
        vn2.get_data_mut(),
        auxv.get_data_mut(),
        f.get_data_mut(),
        ldf,
        tol3z,
    ))
}

macro_rules! laqps_wrapper {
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
            nb: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            jpvt: &mut FortranArray<i32>,
            tau: &mut FortranArray<$t>,
            vn1: &mut FortranArray<$r>,
            vn2: &mut FortranArray<$r>,
            auxv: &mut FortranArray<$t>,
            f: &mut FortranArray<$t>,
            ldf: i32,
        ) -> Result<i32> {
            laqps(m, n, offset, nb, a, lda, jpvt, tau, vn1, vn2, auxv, f, ldf)
        }
    };
}

laqps_wrapper!(
    /// Real Single Precision implementation of laqps
    slaqps,
    f32,
    f32
);
laqps_wrapper!(
    /// Real Double Precision implementation of laqps
    dlaqps,
    f64,
    f64
);
laqps_wrapper!(
    /// Complex Single Precision implementation of laqps
    claqps,
    Complex<f32>,
    f32
);
laqps_wrapper!(
    /// Complex Double Precision implementation of laqps
    zlaqps,
    Complex<f64>,
    f64
);
