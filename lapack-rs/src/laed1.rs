//! Computes the updated eigensystem of a diagonal matrix after modification
//! by a rank-one symmetric matrix (tridiagonal divide and conquer).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed1` computes the updated eigensystem of a diagonal matrix after
//! modification by a rank-one symmetric matrix `T = Q(in) ( D(in) +
//! RHO * Z*Zᵀ ) Q(in)ᵀ = Q(out) * D(out) * Q(out)ᵀ`, where `Z = Q(in)ᵀ * u`
//! with `u` a vector of length `n` with ones in the `cutpnt` and `cutpnt+1`
//! components and zeros elsewhere. It deflates ([`crate::laed2`]), solves the
//! secular equation and updates the eigenvectors ([`crate::laed3`]). The
//! forms are `slaed1` and `dlaed1`.
//!
//! # Arguments
//! - `n`: The dimension of the symmetric tridiagonal matrix.
//! - `d`: `[in,out]` the eigenvalues of the two submatrices; on exit the
//!   eigenvalues of the modified matrix.
//! - `q`, `ldq`: `[in,out]` the eigenvectors of the two submatrices (stored
//!   block-diagonally); on exit the eigenvectors of the modified matrix.
//! - `indxq`: `[in,out]` the permutation sorting the two halves; on exit the
//!   permutation that sorts `d`.
//! - `rho`: The subdiagonal entry used to create the rank-one modification.
//! - `cutpnt`: The location of the last eigenvalue in the leading
//!   submatrix, `min(1, n) <= cutpnt <= n/2`.
//! - `work`, `iwork` (`4n`): Workspace. The reference documents `work` as
//!   `4n + n²`, which is too small when almost nothing deflates;
//!   [`laed1_work_size`] gives a length that always suffices (`4n + 2n²`).
//!
//! # Errors
//! Validates `n` (1), `ldq` (4), `cutpnt` (7) and the documented `work` length
//! (8); `work` (8) is also reported when it turns out too short for the
//! non-deflated part (only known after deflation has run).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(1)` if an eigenvalue did not converge.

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
use crate::laed2::laed2;
use crate::laed3::laed3;
use crate::laed4::{dlaed4_k, slaed4_k};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::lamrg_slices;
use crate::lapy2::{dlapy2, slapy2};

/// A `work` length that always suffices for `slaed1`/`dlaed1` on order `n`:
/// `4n + 2n²` (the reference's documented `4n + n²` can be too small).
#[must_use]
pub const fn laed1_work_size(n: i32) -> i32 {
    if n <= 0 { 1 } else { 4 * n + 2 * n * n }
}

macro_rules! laed1_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lapy2:ident, $laed4:ident, $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            d: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            indxq: &mut FortranArray<i32>,
            rho: &mut $t,
            cutpnt: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            laed1(
                n, d.get_data_mut(), q.get_data_mut(), ldq, indxq.get_data_mut(), rho, cutpnt,
                work.get_data_mut(), iwork.get_data_mut(), $lamch(MachineParam::Eps), $lapy2,
                $laed4, $nrm2,
            )
        }
    };
}

laed1_wrapper!(
    /// Real Single Precision implementation of laed1
    slaed1,
    f32,
    slamch,
    slapy2,
    slaed4_k,
    snrm2
);
laed1_wrapper!(
    /// Real Double Precision implementation of laed1
    dlaed1,
    f64,
    dlamch,
    dlapy2,
    dlaed4_k,
    dnrm2
);

/// The kernel on flat slices.
pub(crate) fn laed1<R: RealScalar>(
    n: i32,
    d: &mut [R],
    q: &mut [R],
    ldq: i32,
    indxq: &mut [i32],
    rho: &mut R,
    cutpnt: i32,
    work: &mut [R],
    iwork: &mut [i32],
    eps: R,
    lapy2: fn(R, R) -> R,
    laed4: fn(i32, i32, &[R], &[R], &mut [R], R) -> (R, i32),
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDQ must be at least max(1, N)",
        ));
    }
    if 1.min(n / 2) > cutpnt || n / 2 < cutpnt {
        return Err(LapackError::invalid_argument(
            7,
            "CUTPNT must be in min(1, N/2)..=N/2",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    if (work.len() as i64) < 4 * i64::from(n) + i64::from(n) * i64::from(n) {
        return Err(LapackError::invalid_argument(
            8,
            "WORK must hold at least 4N + N² elements",
        ));
    }
    let (nu, ld, cp) = (n as usize, ldq as usize, cutpnt as usize);
    // The following values are integer pointers which indicate the portion
    // of the workspace used by a particular array in DLAED2 and DLAED3.
    let iz = 0usize;
    let idlmda = iz + nu;
    let iw = idlmda + nu;
    let iq2 = iw + nu;
    let indx = 0usize;
    let indxc = indx + nu;
    let coltyp = indxc + nu;
    let indxp = coltyp + nu;

    // Form the z-vector which consists of the last row of Q_1 and the first
    // row of Q_2.
    for j in 0..cp {
        work[iz + j] = q[(cp - 1) + j * ld];
    }
    let zpp1 = cp + 1;
    for j in 0..(nu - cp) {
        work[iz + cp + j] = q[(zpp1 - 1) + (zpp1 - 1 + j) * ld];
    }
    // Deflate eigenvalues.
    let k;
    {
        // Disjoint views of WORK: Z | DLAMBDA | W | Q2 ...
        let (z_part, rest) = work.split_at_mut(idlmda);
        let (dl_part, rest) = rest.split_at_mut(nu);
        let (w_part, q2_part) = rest.split_at_mut(nu);
        let (ix, rest) = iwork.split_at_mut(indxc);
        let (ic, rest) = rest.split_at_mut(nu);
        let (ct, ip) = rest.split_at_mut(nu);
        let mut ctot4 = [-1i32; 4];
        let kk = laed2(
            n,
            cutpnt,
            d,
            q,
            ldq,
            indxq,
            rho,
            &mut z_part[..nu],
            dl_part,
            w_part,
            q2_part,
            ix,
            ic,
            &mut ip[..nu],
            ct,
            &mut ctot4,
            eps,
            lapy2,
        )?;
        k = kk as usize;
        // COLTYP holds N entries but the reference stores four: with N < 4
        // the extra ones land in the start of INDXP.
        if ctot4[0] >= 0 {
            for (j, &c) in ctot4.iter().enumerate().skip(nu) {
                ip[j - nu] = c;
            }
        }
    }
    let _ = (indxc, coltyp, indxp);
    if k != 0 {
        let ct0 = iwork[coltyp] as usize;
        let ct1 = iwork[coltyp + 1] as usize;
        let ct2 = iwork[coltyp + 2] as usize;
        let is = (ct0 + ct1) * cp + (ct1 + ct2) * (nu - cp) + iq2;
        // The reference never checks LWORK and `4N + N²` is too small when
        // little deflates (`laed1_work_size` gives the real bound); refuse
        // rather than index past the end.
        let need = is + k * (ct0 + ct1).max(ct1 + ct2).max(1);
        if work.len() < need {
            return Err(LapackError::invalid_argument(
                8,
                "WORK too small for the number of non-deflated values; see laed1_work_size",
            ));
        }
        // Solve Secular Equation.
        let ctot: Vec<i32> = iwork[coltyp..coltyp + 4].to_vec();
        let indx_c: Vec<i32> = iwork[indxc..indxc + nu].to_vec();
        let dl: Vec<R> = work[idlmda..idlmda + nu].to_vec();
        let q2: Vec<R> = work[iq2..is].to_vec();
        let (w_all, s_all) = work.split_at_mut(is);
        let w = &mut w_all[iw..iw + nu];
        let info = laed3(
            k as i32, n, cutpnt, d, q, ldq, *rho, &dl, &q2, &indx_c, &ctot, w, s_all, laed4, nrm2,
        )?;
        if info != 0 {
            return Ok(info);
        }
        // Prepare the INDXQ sorting permutation.
        lamrg_slices(k as i32, n - k as i32, &d[..nu], 1, -1, &mut indxq[..nu]);
    } else {
        for i in 1..=nu {
            indxq[i - 1] = i as i32;
        }
    }
    Ok(0)
}
