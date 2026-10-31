//! Finds the roots of the secular equation and the eigenvectors of the
//! updated system (for [`crate::laed7`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed9` finds the roots of the secular equation between `kstart` and
//! `kstop` ([`crate::laed4`]) and computes the corresponding eigenvectors
//! of the `k`-by-`k` system. The forms are `slaed9` and `dlaed9`.
//!
//! # Arguments
//! See the reference documentation: `k` the number of non-deflated
//! eigenvalues, `kstart`/`kstop` the range of roots to find, `n` the order,
//! `d` the updated eigenvalues (out), `q` workspace/eigenvector storage,
//! `rho` the scalar, `dlambda` the original eigenvalues, `w` the updating
//! vector, `s` the eigenvectors (out), `lds` its leading dimension.
//!
//! # Errors
//! Validates `k` (1), `kstart` (2), `kstop` (3), `n` (4), `ldq` (7), `lds`
//! (12).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the `i`-th root failed to converge.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::many_single_char_names,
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

use crate::blas::nrm2::{dnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::laed4::{dlaed4_k, slaed4_k};

macro_rules! laed9_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $laed4:ident, $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            k: i32,
            kstart: i32,
            kstop: i32,
            n: i32,
            d: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            rho: $t,
            dlambda: &FortranArray<$t>,
            w: &mut FortranArray<$t>,
            s: &mut FortranArray<$t>,
            lds: i32,
        ) -> Result<i32> {
            laed9(
                k, kstart, kstop, n, d.get_data_mut(), q.get_data_mut(), ldq, rho,
                dlambda.get_data(), w.get_data_mut(), s.get_data_mut(), lds, $laed4, $nrm2,
            )
        }
    };
}

laed9_wrapper!(
    /// Real Single Precision implementation of laed9
    slaed9,
    f32,
    slaed4_k,
    snrm2
);
laed9_wrapper!(
    /// Real Double Precision implementation of laed9
    dlaed9,
    f64,
    dlaed4_k,
    dnrm2
);

fn sign<R: RealScalar>(mag: R, s: R) -> R {
    if s.is_sign_negative() {
        -mag.abs()
    } else {
        mag.abs()
    }
}

pub(crate) fn laed9<R: RealScalar>(
    k: i32,
    kstart: i32,
    kstop: i32,
    n: i32,
    d: &mut [R],
    q: &mut [R],
    ldq: i32,
    rho: R,
    dlambda: &[R],
    w: &mut [R],
    s: &mut [R],
    lds: i32,
    laed4: fn(i32, i32, &[R], &[R], &mut [R], R) -> (R, i32),
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
) -> Result<i32> {
    if k < 0 {
        return Err(LapackError::invalid_argument(1, "K must be non-negative"));
    }
    if kstart < 1 || kstart > 1.max(k) {
        return Err(LapackError::invalid_argument(2, "KSTART is out of range"));
    }
    if 1.max(kstop) < kstart || kstop > 1.max(k) {
        return Err(LapackError::invalid_argument(3, "KSTOP is out of range"));
    }
    if n < k {
        return Err(LapackError::invalid_argument(4, "N must be at least K"));
    }
    if ldq < 1.max(k) {
        return Err(LapackError::invalid_argument(
            7,
            "LDQ must be at least max(1, K)",
        ));
    }
    if lds < 1.max(k) {
        return Err(LapackError::invalid_argument(
            12,
            "LDS must be at least max(1, K)",
        ));
    }
    if k == 0 {
        return Ok(0);
    }
    let (ku, ld, lds_u) = (k as usize, ldq as usize, lds as usize);
    for j in kstart..=kstop {
        let col = (j as usize - 1) * ld;
        let (lam, info) = laed4(k, j, &dlambda[..ku], &w[..ku], &mut q[col..col + ku], rho);
        d[j as usize - 1] = lam;
        if info != 0 {
            // If the zero finder fails, the computation is terminated.
            return Ok(info);
        }
    }
    if ku == 1 || ku == 2 {
        for i in 0..ku {
            for j in 0..ku {
                s[j + i * lds_u] = q[j + i * ld];
            }
        }
        return Ok(0);
    }
    // Compute updated W.
    for i in 0..ku {
        s[i] = w[i];
    }
    // Initialize W(I) = Q(I,I)
    for i in 0..ku {
        w[i] = q[i + i * ld];
    }
    for j in 1..=ku {
        let col = (j - 1) * ld;
        for i in 1..j {
            w[i - 1] = w[i - 1] * (q[col + i - 1] / (dlambda[i - 1] - dlambda[j - 1]));
        }
        for i in (j + 1)..=ku {
            w[i - 1] = w[i - 1] * (q[col + i - 1] / (dlambda[i - 1] - dlambda[j - 1]));
        }
    }
    for i in 0..ku {
        w[i] = sign((-w[i]).sqrt(), s[i]);
    }
    // Compute eigenvectors of the modified rank-1 modification.
    for j in 1..=ku {
        let col = (j - 1) * ld;
        for i in 1..=ku {
            q[col + i - 1] = w[i - 1] / q[col + i - 1];
        }
        let temp = nrm2(k, &FortranArray::new(&q[col..col + ku], &[ku]), 1);
        for i in 1..=ku {
            s[(i - 1) + (j - 1) * lds_u] = q[col + i - 1] / temp;
        }
    }
    Ok(0)
}
