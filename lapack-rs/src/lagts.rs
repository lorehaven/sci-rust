//! Solves the system `(T - λI)x = y` or `(T - λI)ᵀx = y` with the
//! factorization from [`crate::lagtf`].
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lagts` may be used to solve one of the systems `(T - λI)x = y` or
//! `(T - λI)ᵀx = y`, where `T` is an `n` by `n` tridiagonal matrix, using
//! the LU factorization computed by [`crate::lagtf`]. With a negative `job`
//! it perturbs tiny pivots to avoid overflow. The forms are `slagts` and
//! `dlagts`.
//!
//! # Arguments
//! - `job`: `1` solve `(T-λI)x=y`; `2` solve `(T-λI)ᵀx=y`; `-1` / `-2` the
//!   same, perturbing tiny pivots. `0` and `|job| > 2` are rejected.
//! - `n`: The order of the matrix.
//! - `a`, `b`, `c`, `d`, `in_`: The factorization from `lagtf`.
//! - `y`: `[in,out]` the right-hand side, overwritten by the solution.
//! - `tol`: `[in,out]` for `job < 0`: the perturbation size; if `<= 0` on
//!   entry it is set from the matrix.
//!
//! # Errors
//! Validates `job` (1) and `n` (2).
//!
//! # Returns
//! `Ok(0)` on success; for positive `job`, `Ok(k)` if the `k`-th pivot made
//! overflow likely.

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

macro_rules! lagts_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: i32,
            n: i32,
            a: &FortranArray<$t>,
            b: &FortranArray<$t>,
            c: &FortranArray<$t>,
            d: &FortranArray<$t>,
            in_: &FortranArray<i32>,
            y: &mut FortranArray<$t>,
            tol: &mut $t,
        ) -> Result<i32> {
            lagts(
                job,
                n,
                a.get_data(),
                b.get_data(),
                c.get_data(),
                d.get_data(),
                in_.get_data(),
                y.get_data_mut(),
                tol,
                $lamch(MachineParam::Eps),
                $lamch(MachineParam::SafeMin),
            )
        }
    };
}

lagts_wrapper!(
    /// Real Single Precision implementation of lagts
    slagts,
    f32,
    slamch
);
lagts_wrapper!(
    /// Real Double Precision implementation of lagts
    dlagts,
    f64,
    dlamch
);

fn sign<R: RealScalar>(mag: R, s: R) -> R {
    if s.is_sign_negative() {
        -mag.abs()
    } else {
        mag.abs()
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
pub(crate) fn lagts<R: RealScalar>(
    job: i32,
    n: i32,
    a: &[R],
    b: &[R],
    c: &[R],
    d: &[R],
    ind: &[i32],
    y: &mut [R],
    tol: &mut R,
    eps: R,
    sfmin: R,
) -> Result<i32> {
    if job.abs() > 2 || job == 0 {
        return Err(LapackError::invalid_argument(1, "JOB must be +-1 or +-2"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let nu = n as usize;
    let bignum = one / sfmin;
    if job < 0 && *tol <= zero {
        let mut t = a[0].abs();
        if nu > 1 {
            t = t.max(a[1].abs()).max(b[0].abs());
        }
        for k in 3..=nu {
            t = t
                .max(a[k - 1].abs())
                .max(b[k - 2].abs())
                .max(d[k - 3].abs());
        }
        t = t * eps;
        if t == zero {
            t = eps;
        }
        *tol = t;
    }
    let tol = *tol;
    // One division step shared by every branch; `perturb` selects the
    // job < 0 behaviour. Returns Err(k) when the solve must stop.
    let step = |y_k_in: R, ak_in: R, perturb: bool, k: usize| -> std::result::Result<R, i32> {
        let mut temp = y_k_in;
        let mut ak = ak_in;
        let mut pert = sign(tol, ak);
        loop {
            let absak = ak.abs();
            if absak < one {
                if absak < sfmin {
                    if absak == zero || temp.abs() * sfmin > absak {
                        if perturb {
                            ak = ak + pert;
                            pert = (one + one) * pert;
                            continue;
                        }
                        return Err(k as i32);
                    }
                    temp = temp * bignum;
                    ak = ak * bignum;
                } else if temp.abs() > absak * bignum {
                    if perturb {
                        ak = ak + pert;
                        pert = (one + one) * pert;
                        continue;
                    }
                    return Err(k as i32);
                }
            }
            return Ok(temp / ak);
        }
    };
    let perturb = job < 0;
    if job.abs() == 1 {
        for k in 2..=nu {
            if ind[k - 2] == 0 {
                y[k - 1] = y[k - 1] - c[k - 2] * y[k - 2];
            } else {
                let temp = y[k - 2];
                y[k - 2] = y[k - 1];
                y[k - 1] = temp - c[k - 2] * y[k - 1];
            }
        }
        for k in (1..=nu).rev() {
            let temp = if k + 2 <= nu {
                y[k - 1] - b[k - 1] * y[k] - d[k - 1] * y[k + 1]
            } else if k + 1 == nu {
                y[k - 1] - b[k - 1] * y[k]
            } else {
                y[k - 1]
            };
            match step(temp, a[k - 1], perturb, k) {
                Ok(v) => y[k - 1] = v,
                Err(info) => return Ok(info),
            }
        }
    } else {
        for k in 1..=nu {
            let temp = if k >= 3 {
                y[k - 1] - b[k - 2] * y[k - 2] - d[k - 3] * y[k - 3]
            } else if k == 2 {
                y[k - 1] - b[k - 2] * y[k - 2]
            } else {
                y[k - 1]
            };
            match step(temp, a[k - 1], perturb, k) {
                Ok(v) => y[k - 1] = v,
                Err(info) => return Ok(info),
            }
        }
        for k in (2..=nu).rev() {
            if ind[k - 2] == 0 {
                y[k - 2] = y[k - 2] - c[k - 2] * y[k - 1];
            } else {
                let temp = y[k - 2];
                y[k - 2] = y[k - 1];
                y[k - 1] = temp - c[k - 2] * y[k - 1];
            }
        }
    }
    Ok(0)
}
