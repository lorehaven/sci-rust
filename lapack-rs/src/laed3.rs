//! Finds the roots of the secular equation and updates the eigenvectors.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed3` finds the roots of the secular equation, as defined by the values
//! in `d`, `w` and `rho` (using [`crate::laed4`]), between `1` and `k`. It
//! makes the appropriate calls to `laed4` and then updates the eigenvectors
//! by multiplying the matrix of eigenvectors of the pair of eigensystems
//! being combined by the matrix of eigenvectors of the `k`-by-`k` system
//! which is solved here. The forms are `slaed3` and `dlaed3`.
//!
//! # Arguments
//! See the reference documentation: `k` is the number of non-deflated
//! eigenvalues, `n` the order of the whole problem, `n1` the size of the
//! first half; `d` returns the updated eigenvalues, `q` the eigenvectors;
//! `rho`, `dlambda`, `q2`, `indx`, `ctot`, `w` and `s` are the quantities
//! prepared by [`crate::laed2`].
//!
//! # Errors
//! Validates `k` (1), `n` (2) and `ldq` (6).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the `i`-th secular-equation root failed to
//! converge.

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
    clippy::similar_names,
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

use crate::blas::gemm::gemm;
use crate::blas::nrm2::{dnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::laed4::{dlaed4_k, slaed4_k};
use crate::options::Trans;

macro_rules! laed3_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $laed4:ident, $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            k: i32,
            n: i32,
            n1: i32,
            d: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            rho: $t,
            dlambda: &FortranArray<$t>,
            q2: &FortranArray<$t>,
            indx: &FortranArray<i32>,
            ctot: &FortranArray<i32>,
            w: &mut FortranArray<$t>,
            s: &mut FortranArray<$t>,
        ) -> Result<i32> {
            laed3(
                k, n, n1, d.get_data_mut(), q.get_data_mut(), ldq, rho, dlambda.get_data(),
                q2.get_data(), indx.get_data(), ctot.get_data(), w.get_data_mut(),
                s.get_data_mut(), $laed4, $nrm2,
            )
        }
    };
}

laed3_wrapper!(
    /// Real Single Precision implementation of laed3
    slaed3,
    f32,
    slaed4_k,
    snrm2
);
laed3_wrapper!(
    /// Real Double Precision implementation of laed3
    dlaed3,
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

pub(crate) fn laed3<R: RealScalar>(
    k: i32,
    n: i32,
    n1: i32,
    d: &mut [R],
    q: &mut [R],
    ldq: i32,
    rho: R,
    dlambda: &[R],
    q2: &[R],
    indx: &[i32],
    ctot: &[i32],
    w: &mut [R],
    s: &mut [R],
    laed4: fn(i32, i32, &[R], &[R], &mut [R], R) -> (R, i32),
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
) -> Result<i32> {
    if k < 0 {
        return Err(LapackError::invalid_argument(1, "K must be non-negative"));
    }
    if n < k {
        return Err(LapackError::invalid_argument(2, "N must be at least K"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDQ must be at least max(1, N)",
        ));
    }
    if k == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let (ku, nu, ld) = (k as usize, n as usize, ldq as usize);
    // Solve the secular equation for each root.
    for j in 1..=ku {
        let col = (j - 1) * ld;
        let (lam, info) = laed4(
            k,
            j as i32,
            &dlambda[..ku],
            &w[..ku],
            &mut q[col..col + ku],
            rho,
        );
        d[j - 1] = lam;
        if info != 0 {
            // If the zero finder fails, the computation is terminated.
            return Ok(info);
        }
    }
    if ku != 1 {
        if ku == 2 {
            for j in 1..=ku {
                let col = (j - 1) * ld;
                w[0] = q[col];
                w[1] = q[col + 1];
                let ii = indx[0] as usize;
                q[col] = w[ii - 1];
                let ii = indx[1] as usize;
                q[col + 1] = w[ii - 1];
            }
        } else {
            // Compute updated W.
            s[..ku].copy_from_slice(&w[..ku]);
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
                    s[i - 1] = w[i - 1] / q[col + i - 1];
                }
                let temp = nrm2(k, &FortranArray::new(&s[..ku], &[ku]), 1);
                for i in 1..=ku {
                    let ii = indx[i - 1] as usize;
                    q[col + i - 1] = s[ii - 1] / temp;
                }
            }
        }
    }
    // Compute the updated eigenvectors.
    let n1u = n1 as usize;
    let n2 = nu - n1u;
    let n12 = (ctot[0] + ctot[1]) as usize;
    let n23 = (ctot[1] + ctot[2]) as usize;
    // DLACPY('A', N23, K, Q(CTOT(1)+1, 1), LDQ, S, N23)
    let c1 = ctot[0] as usize;
    for j in 0..ku {
        s[j * n23..j * n23 + n23].copy_from_slice(&q[j * ld + c1..j * ld + c1 + n23]);
    }
    let iq2 = n1u * n12;
    if n23 != 0 {
        let a = FortranArray::new(&q2[iq2..iq2 + n2 * n23], &[n2.max(1), n23]);
        let b = FortranArray::new(&s[..n23 * ku], &[n23, ku]);
        let mut c = FortranArray::new(&vec![zero; n2.max(1) * ku], &[n2.max(1), ku]);
        gemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            n2 as i32,
            k,
            n23 as i32,
            one,
            &a,
            n2.max(1) as i32,
            &b,
            n23 as i32,
            zero,
            &mut c,
            n2.max(1) as i32,
        )?;
        for j in 0..ku {
            q[j * ld + n1u..j * ld + n1u + n2]
                .copy_from_slice(&c.get_data()[j * n2.max(1)..j * n2.max(1) + n2]);
        }
    } else {
        for j in 0..ku {
            for v in &mut q[j * ld + n1u..j * ld + n1u + n2] {
                *v = zero;
            }
        }
    }
    // DLACPY('A', N12, K, Q, LDQ, S, N12)
    for j in 0..ku {
        s[j * n12..j * n12 + n12].copy_from_slice(&q[j * ld..j * ld + n12]);
    }
    if n12 != 0 {
        let a = FortranArray::new(&q2[..n1u * n12], &[n1u.max(1), n12]);
        let b = FortranArray::new(&s[..n12 * ku], &[n12, ku]);
        let mut c = FortranArray::new(&vec![zero; n1u.max(1) * ku], &[n1u.max(1), ku]);
        gemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            n1,
            k,
            n12 as i32,
            one,
            &a,
            n1u.max(1) as i32,
            &b,
            n12 as i32,
            zero,
            &mut c,
            n1u.max(1) as i32,
        )?;
        for j in 0..ku {
            q[j * ld..j * ld + n1u]
                .copy_from_slice(&c.get_data()[j * n1u.max(1)..j * n1u.max(1) + n1u]);
        }
    } else {
        for j in 0..ku {
            for v in &mut q[j * ld..j * ld + n1u] {
                *v = zero;
            }
        }
    }
    Ok(0)
}
