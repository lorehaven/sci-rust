//! Computes an LU factorization of `T - λI`, `T` tridiagonal.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lagtf` factorizes the matrix `(T - λI)`, where `T` is an `n` by `n`
//! tridiagonal matrix and `λ` a scalar, as `T - λI = P*L*U`, with `P` a
//! permutation matrix, `L` unit lower triangular with at most one non-zero
//! sub-diagonal element per column and `U` upper triangular with at most two
//! super-diagonals. It is used by [`crate::stein`] (through [`crate::lagts`])
//! to find eigenvectors by inverse iteration. The forms are `slagtf` and
//! `dlagtf`.
//!
//! # Arguments
//! - `n`: The order of the matrix.
//! - `a`: `[in,out]` the diagonal of `T` (`n`); overwritten by the diagonal
//!   of `U`.
//! - `lambda`: The scalar `λ`.
//! - `b`: `[in,out]` the superdiagonal of `T` (`n-1`); overwritten by the
//!   first superdiagonal of `U`.
//! - `c`: `[in,out]` the subdiagonal of `T` (`n-1`); overwritten by the
//!   multipliers of `L`.
//! - `tol`: Relative tolerance for declaring a pivot negligible.
//! - `d`: `[out]` the second superdiagonal of `U` (`n-2`).
//! - `in_`: `[out]` pivot indicators; `in_[n]` is 0 if `U(n,n)` is non-zero
//!   (to tolerance), else the index of the first negligible pivot.
//!
//! # Errors
//! Validates `n` (1).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};

macro_rules! lagtf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            a: &mut FortranArray<$t>,
            lambda: $t,
            b: &mut FortranArray<$t>,
            c: &mut FortranArray<$t>,
            tol: $t,
            d: &mut FortranArray<$t>,
            in_: &mut FortranArray<i32>,
        ) -> Result<()> {
            lagtf(
                n,
                a.get_data_mut(),
                lambda,
                b.get_data_mut(),
                c.get_data_mut(),
                tol,
                d.get_data_mut(),
                in_.get_data_mut(),
                $lamch(MachineParam::Eps),
            )
        }
    };
}

lagtf_wrapper!(
    /// Real Single Precision implementation of lagtf
    slagtf,
    f32,
    slamch
);
lagtf_wrapper!(
    /// Real Double Precision implementation of lagtf
    dlagtf,
    f64,
    dlamch
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp
)]
pub(crate) fn lagtf<R: RealScalar>(
    n: i32,
    a: &mut [R],
    lambda: R,
    b: &mut [R],
    c: &mut [R],
    tol: R,
    d: &mut [R],
    ind: &mut [i32],
    eps: R,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if n == 0 {
        return Ok(());
    }
    let zero = R::zero();
    let nu = n as usize;
    a[0] = a[0] - lambda;
    ind[nu - 1] = 0;
    if nu == 1 {
        if a[0] == zero {
            ind[0] = 1;
        }
        return Ok(());
    }
    let tl = tol.max(eps);
    let mut scale1 = a[0].abs() + b[0].abs();
    for k in 1..nu {
        // 1-based K = k; arrays are 0-based.
        a[k] = a[k] - lambda;
        let mut scale2 = c[k - 1].abs() + a[k].abs();
        if k < nu - 1 {
            scale2 = scale2 + b[k].abs();
        }
        let piv1 = if a[k - 1] == zero {
            zero
        } else {
            a[k - 1].abs() / scale1
        };
        let piv2;
        if c[k - 1] == zero {
            ind[k - 1] = 0;
            piv2 = zero;
            scale1 = scale2;
            if k < nu - 1 {
                d[k - 1] = zero;
            }
        } else {
            piv2 = c[k - 1].abs() / scale2;
            if piv2 <= piv1 {
                ind[k - 1] = 0;
                scale1 = scale2;
                c[k - 1] = c[k - 1] / a[k - 1];
                a[k] = a[k] - c[k - 1] * b[k - 1];
                if k < nu - 1 {
                    d[k - 1] = zero;
                }
            } else {
                ind[k - 1] = 1;
                let mult = a[k - 1] / c[k - 1];
                a[k - 1] = c[k - 1];
                let temp = a[k];
                a[k] = b[k - 1] - mult * temp;
                if k < nu - 1 {
                    d[k - 1] = b[k];
                    b[k] = -(mult * d[k - 1]);
                }
                b[k - 1] = temp;
                c[k - 1] = mult;
            }
        }
        if piv1.max(piv2) <= tl && ind[nu - 1] == 0 {
            ind[nu - 1] = k as i32;
        }
    }
    if a[nu - 1].abs() <= scale1 * tl && ind[nu - 1] == 0 {
        ind[nu - 1] = n;
    }
    Ok(())
}
