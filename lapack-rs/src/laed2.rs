//! Merges the two sets of eigenvalues together into a single sorted set and
//! deflates the secular equation.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed2` merges the two sets of eigenvalues of the two halves of a
//! divide-and-conquer step into one sorted set, and deflates the secular
//! equation: eigenvalues are deflated when an element of the updating vector
//! is negligible, or when two eigenvalues are close enough that a Givens
//! rotation can make one component of the vector zero. The forms are
//! `slaed2` and `dlaed2`.
//!
//! # Arguments
//! `n` is the order of the problem, `n1` the size of the first half
//! (`min(1, n/2) <= n1 <= n/2`), `d` the eigenvalues (sorted within each
//! half through `indxq`), `q` the eigenvectors of the two halves, `rho` the
//! updating scalar (replaced by `|2*rho|`), `z` the updating vector (scaled
//! by `1/sqrt(2)`); `dlambda`, `w`, `q2`, `indx`, `indxc`, `indxp` and
//! `coltyp` are outputs/workspace as in the reference.
//!
//! # Errors
//! Validates `n` (2), `n1` (3) and `ldq` (6).
//!
//! # Returns
//! `Ok(k)`, the number of non-deflated eigenvalues.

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

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::lamrg_slices;
use crate::lapy2::{dlapy2, slapy2};

macro_rules! laed2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lapy2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            n1: i32,
            d: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            indxq: &mut FortranArray<i32>,
            rho: &mut $t,
            z: &mut FortranArray<$t>,
            dlambda: &mut FortranArray<$t>,
            w: &mut FortranArray<$t>,
            q2: &mut FortranArray<$t>,
            indx: &mut FortranArray<i32>,
            indxc: &mut FortranArray<i32>,
            indxp: &mut FortranArray<i32>,
            coltyp: &mut FortranArray<i32>,
        ) -> Result<i32> {
            laed2(
                n, n1, d.get_data_mut(), q.get_data_mut(), ldq, indxq.get_data_mut(), rho,
                z.get_data_mut(), dlambda.get_data_mut(), w.get_data_mut(), q2.get_data_mut(),
                indx.get_data_mut(), indxc.get_data_mut(), indxp.get_data_mut(),
                coltyp.get_data_mut(), &mut [0; 4], $lamch(MachineParam::Eps), $lapy2,
            )
        }
    };
}

laed2_wrapper!(
    /// Real Single Precision implementation of laed2
    slaed2,
    f32,
    slamch,
    slapy2
);
laed2_wrapper!(
    /// Real Double Precision implementation of laed2
    dlaed2,
    f64,
    dlamch,
    dlapy2
);

fn idamax<R: RealScalar>(x: &[R]) -> usize {
    let mut best = 0;
    let mut dmax = x[0].abs();
    for (i, v) in x.iter().enumerate().skip(1) {
        if v.abs() > dmax {
            best = i;
            dmax = v.abs();
        }
    }
    best + 1
}

/// The kernel on flat slices; returns `k`.
pub(crate) fn laed2<R: RealScalar>(
    n: i32,
    n1: i32,
    d: &mut [R],
    q: &mut [R],
    ldq: i32,
    indxq: &mut [i32],
    rho: &mut R,
    z: &mut [R],
    dlambda: &mut [R],
    w: &mut [R],
    q2: &mut [R],
    indx: &mut [i32],
    indxc: &mut [i32],
    indxp: &mut [i32],
    coltyp: &mut [i32],
    ctot_out: &mut [i32; 4],
    eps: R,
    lapy2: fn(R, R) -> R,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDQ must be at least max(1, N)",
        ));
    }
    if 1.min(n / 2) > n1 || n / 2 < n1 {
        return Err(LapackError::invalid_argument(3, "N1 is out of range"));
    }
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let eight = two * two * two;
    let (nu, n1u, ld) = (n as usize, n1 as usize, ldq as usize);
    let n2u = nu - n1u;
    let n1p1 = n1u + 1;
    // 1-based views of the work arrays and of column `c` of Q.
    macro_rules! qcol {
        ($c:expr) => {
            ($c - 1) * ld
        };
    }

    if *rho < zero {
        for v in &mut z[n1u..nu] {
            *v = -one * *v;
        }
    }
    // Normalize z so that norm(z) = 1. Since z is the concatenation of two
    // normalized vectors, norm2(z) = sqrt(2).
    let t = one / two.sqrt();
    for v in &mut z[..nu] {
        *v = t * *v;
    }
    // RHO = ABS( norm(z)**2 * RHO )
    *rho = (two * *rho).abs();
    // Sort the eigenvalues into increasing order
    for i in n1p1..=nu {
        indxq[i - 1] += n1;
    }
    // re-integrate the deflated parts from the last pass
    for i in 1..=nu {
        dlambda[i - 1] = d[(indxq[i - 1] - 1) as usize];
    }
    lamrg_slices(n1, n - n1, &dlambda[..nu], 1, 1, &mut indxc[..nu]);
    for i in 1..=nu {
        indx[i - 1] = indxq[(indxc[i - 1] - 1) as usize];
    }
    // Calculate the allowable deflation tolerance
    let imax = idamax(&z[..nu]);
    let jmax = idamax(&d[..nu]);
    let tol = eight * eps * d[jmax - 1].abs().gmax(z[imax - 1].abs());

    // If the rank-1 modifier is small enough, no more needs to be done
    // except to reorganize Q so that its columns correspond with the
    // elements in D.
    if *rho * z[imax - 1].abs() <= tol {
        let mut iq2 = 1usize;
        for j in 1..=nu {
            let i = indx[j - 1] as usize;
            q2[iq2 - 1..iq2 - 1 + nu].copy_from_slice(&q[qcol!(i)..qcol!(i) + nu]);
            dlambda[j - 1] = d[i - 1];
            iq2 += nu;
        }
        // DLACPY('A', N, N, Q2, N, Q, LDQ)
        for j in 0..nu {
            q[j * ld..j * ld + nu].copy_from_slice(&q2[j * nu..j * nu + nu]);
        }
        d[..nu].copy_from_slice(&dlambda[..nu]);
        return Ok(0);
    }

    // If there are multiple eigenvalues then the problem deflates. Here the
    // number of equal eigenvalues are found. As each equal eigenvalue is
    // found, an elementary reflector is computed to rotate the corresponding
    // eigensubspace so that the corresponding components of Z are zero in
    // this new basis.
    for i in 1..=n1u {
        coltyp[i - 1] = 1;
    }
    for i in n1p1..=nu {
        coltyp[i - 1] = 3;
    }
    let mut k = 0usize;
    let mut k2 = nu + 1;
    let mut pj = 0usize;
    let mut j = 1usize;
    let mut started = false;
    // Phase 1 (DO 70): skip deflated leading entries until the first live one.
    while j <= nu {
        let nj = indx[j - 1] as usize;
        if *rho * z[nj - 1].abs() <= tol {
            // Deflate due to small z component.
            k2 -= 1;
            coltyp[nj - 1] = 4;
            indxp[k2 - 1] = nj as i32;
            if j == nu {
                break;
            }
            j += 1;
        } else {
            pj = nj;
            started = true;
            break;
        }
    }
    if started {
        // Phase 2 (label 80): pair PJ with the next live component.
        loop {
            j += 1;
            if j > nu {
                break;
            }
            let nj = indx[j - 1] as usize;
            if *rho * z[nj - 1].abs() <= tol {
                // Deflate due to small z component.
                k2 -= 1;
                coltyp[nj - 1] = 4;
                indxp[k2 - 1] = nj as i32;
            } else {
                // Check if eigenvalues are close enough to allow deflation.
                let mut s = z[pj - 1];
                let mut c = z[nj - 1];
                // Find sqrt(a**2+b**2) without overflow or destructive underflow.
                let tau = lapy2(c, s);
                let t = d[nj - 1] - d[pj - 1];
                c = c / tau;
                s = -s / tau;
                if (t * c * s).abs() <= tol {
                    // Deflation is possible.
                    z[nj - 1] = tau;
                    z[pj - 1] = zero;
                    if coltyp[nj - 1] != coltyp[pj - 1] {
                        coltyp[nj - 1] = 2;
                    }
                    coltyp[pj - 1] = 4;
                    // DROT(N, Q(1,PJ), 1, Q(1,NJ), 1, C, S)
                    for r in 0..nu {
                        let xv = q[qcol!(pj) + r];
                        let yv = q[qcol!(nj) + r];
                        let temp = c * xv + s * yv;
                        q[qcol!(nj) + r] = c * yv - s * xv;
                        q[qcol!(pj) + r] = temp;
                    }
                    let t2 = d[pj - 1] * (c * c) + d[nj - 1] * (s * s);
                    d[nj - 1] = d[pj - 1] * (s * s) + d[nj - 1] * (c * c);
                    d[pj - 1] = t2;
                    k2 -= 1;
                    let mut i = 1usize;
                    loop {
                        if k2 + i <= nu {
                            if d[pj - 1] < d[(indxp[k2 + i - 1] - 1) as usize] {
                                indxp[k2 + i - 2] = indxp[k2 + i - 1];
                                indxp[k2 + i - 1] = pj as i32;
                                i += 1;
                                continue;
                            }
                            indxp[k2 + i - 2] = pj as i32;
                        } else {
                            indxp[k2 + i - 2] = pj as i32;
                        }
                        break;
                    }
                    pj = nj;
                } else {
                    k += 1;
                    dlambda[k - 1] = d[pj - 1];
                    w[k - 1] = z[pj - 1];
                    indxp[k - 1] = pj as i32;
                    pj = nj;
                }
            }
        }
        // Record the last eigenvalue.
        k += 1;
        dlambda[k - 1] = d[pj - 1];
        w[k - 1] = z[pj - 1];
        indxp[k - 1] = pj as i32;
    }

    // Count up the total number of the various types of columns, then form a
    // permutation which positions the four column types into four uniform
    // groups (although one or more of these groups may be empty).
    let mut ctot = [0usize; 4];
    for j in 1..=nu {
        let ct = coltyp[j - 1] as usize;
        ctot[ct - 1] += 1;
    }
    // PSM(*) = Position in SubMatrix (of types 1 through 4)
    let mut psm = [1usize; 4];
    psm[1] = 1 + ctot[0];
    psm[2] = psm[1] + ctot[1];
    psm[3] = psm[2] + ctot[2];
    let k_final = nu - ctot[3];
    // Fill out the INDXC array so that the permutation which it induces will
    // place all type-1 columns first, all type-2 columns next, then all
    // type-3's, and finally all type-4's.
    for j in 1..=nu {
        let js = indxp[j - 1] as usize;
        let ct = coltyp[js - 1] as usize;
        indx[psm[ct - 1] - 1] = js as i32;
        indxc[psm[ct - 1] - 1] = j as i32;
        psm[ct - 1] += 1;
    }
    // Sort the eigenvalues and corresponding eigenvectors into DLAMBDA and Q2
    // respectively. The eigenvalues/vectors which were not deflated go into
    // the first K slots of DLAMBDA and Q2 respectively, while those which were
    // deflated go into the last N - K slots.
    let mut i = 1usize;
    let mut iq1 = 1usize;
    let mut iq2 = 1 + (ctot[0] + ctot[1]) * n1u;
    for _ in 1..=ctot[0] {
        let js = indx[i - 1] as usize;
        q2[iq1 - 1..iq1 - 1 + n1u].copy_from_slice(&q[qcol!(js)..qcol!(js) + n1u]);
        z[i - 1] = d[js - 1];
        i += 1;
        iq1 += n1u;
    }
    for _ in 1..=ctot[1] {
        let js = indx[i - 1] as usize;
        q2[iq1 - 1..iq1 - 1 + n1u].copy_from_slice(&q[qcol!(js)..qcol!(js) + n1u]);
        q2[iq2 - 1..iq2 - 1 + n2u].copy_from_slice(&q[qcol!(js) + n1u..qcol!(js) + n1u + n2u]);
        z[i - 1] = d[js - 1];
        i += 1;
        iq1 += n1u;
        iq2 += n2u;
    }
    for _ in 1..=ctot[2] {
        let js = indx[i - 1] as usize;
        q2[iq2 - 1..iq2 - 1 + n2u].copy_from_slice(&q[qcol!(js) + n1u..qcol!(js) + n1u + n2u]);
        z[i - 1] = d[js - 1];
        i += 1;
        iq2 += n2u;
    }
    iq1 = iq2;
    for _ in 1..=ctot[3] {
        let js = indx[i - 1] as usize;
        q2[iq2 - 1..iq2 - 1 + nu].copy_from_slice(&q[qcol!(js)..qcol!(js) + nu]);
        iq2 += nu;
        z[i - 1] = d[js - 1];
        i += 1;
    }
    // The deflated eigenvalues and their corresponding vectors go back into
    // the last N - K slots of D and Q respectively.
    if k_final < nu {
        // DLACPY('A', N, CTOT(4), Q2(IQ1), N, Q(1, K+1), LDQ)
        for j in 0..ctot[3] {
            let src = iq1 - 1 + j * nu;
            let dst = (k_final + j) * ld;
            q[dst..dst + nu].copy_from_slice(&q2[src..src + nu]);
        }
        d[k_final..nu].copy_from_slice(&z[k_final..nu]);
    }
    // Copy CTOT into COLTYP for referencing in DLAED3.
    // (When N < 4 the reference's write of four entries spills past COLTYP;
    // the caller reproduces that through `ctot_out`.)
    for j in 0..4 {
        ctot_out[j] = ctot[j] as i32;
        if j < coltyp.len() {
            coltyp[j] = ctot[j] as i32;
        }
    }
    let _ = k;
    Ok(k_final as i32)
}
