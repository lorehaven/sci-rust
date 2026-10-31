//! Norm of a complex Hermitian tridiagonal matrix (`clanht`, `zlanht`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lanht` returns the one, infinity, Frobenius or max-modulus norm of a
//! Hermitian tridiagonal matrix with real diagonal `d` and complex
//! off-diagonal `e`.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `n`, `d`, `e`: The order, the diagonal and the subdiagonal.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Norm;

macro_rules! lanht_impl {
    ($(#[$doc:meta])* $name:ident, $r:ty, $cq:ident, $rq:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(norm: Norm, n: i32, d: &FortranArray<$r>, e: &FortranArray<Complex<$r>>) -> $r {
            if n <= 0 {
                return 0.0;
            }
            let nu = n as usize;
            let (dd, ee) = (d.get_data(), e.get_data());
            match norm {
                Norm::Max => {
                    let mut anorm = dd[nu - 1].abs();
                    for i in 0..nu - 1 {
                        let sum = dd[i].abs();
                        if anorm < sum || sum.is_nan() {
                            anorm = sum;
                        }
                        let sum = ee[i].norm();
                        if anorm < sum || sum.is_nan() {
                            anorm = sum;
                        }
                    }
                    anorm
                }
                Norm::One | Norm::Inf => {
                    if nu == 1 {
                        dd[0].abs()
                    } else {
                        let mut anorm = dd[0].abs() + ee[0].norm();
                        let sum = ee[nu - 2].norm() + dd[nu - 1].abs();
                        if anorm < sum || sum.is_nan() {
                            anorm = sum;
                        }
                        for i in 1..nu - 1 {
                            let sum = dd[i].abs() + ee[i].norm() + ee[i - 1].norm();
                            if anorm < sum || sum.is_nan() {
                                anorm = sum;
                            }
                        }
                        anorm
                    }
                }
                Norm::Frobenius => {
                    let (mut scale, mut sum) = (0.0, 1.0);
                    if nu > 1 {
                        $cq(n - 1, e, 1, &mut scale, &mut sum);
                        sum = 2.0 * sum;
                    }
                    $rq(n, d, 1, &mut scale, &mut sum);
                    scale * sum.sqrt()
                }
            }
        }
    };
}

lanht_impl!(
    /// Complex Single Precision implementation of lanht
    clanht,
    f32,
    classq,
    slassq
);
lanht_impl!(
    /// Complex Double Precision implementation of lanht
    zlanht,
    f64,
    zlassq,
    dlassq
);
