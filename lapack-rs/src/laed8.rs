//! Merges the two sets of eigenvalues together into a single sorted set and
//! deflates the secular equation (for [`crate::laed7`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laed8` merges the two sets of eigenvalues of the two halves of a
//! divide-and-conquer step into one sorted set and deflates the secular
//! equation, recording the Givens rotations and permutations used. Unlike
//! [`crate::laed2`] it does not form the permuted `Q2` columns of the
//! non-deflated vectors unless `icompq = 1`. The forms are `slaed8` and
//! `dlaed8`.
//!
//! # Arguments
//! See the reference documentation. `icompq` is 0 (eigenvalues only) or 1
//! (eigenvectors too).
//!
//! # Errors
//! Validates `icompq` (1), `n` (3), `qsiz` (4), `ldq` (7), `cutpnt` (10) and
//! `ldq2` (14).
//!
//! # Returns
//! `Ok(k)`, the number of non-deflated eigenvalues; `givptr` is updated.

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

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::lamrg_slices;
use crate::lapy2::{dlapy2, slapy2};

macro_rules! laed8_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lapy2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            icompq: i32,
            n: i32,
            qsiz: i32,
            d: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            indxq: &mut FortranArray<i32>,
            rho: &mut $t,
            cutpnt: i32,
            z: &mut FortranArray<$t>,
            dlambda: &mut FortranArray<$t>,
            q2: &mut FortranArray<$t>,
            ldq2: i32,
            w: &mut FortranArray<$t>,
            perm: &mut FortranArray<i32>,
            givptr: &mut i32,
            givcol: &mut FortranArray<i32>,
            givnum: &mut FortranArray<$t>,
            indxp: &mut FortranArray<i32>,
            indx: &mut FortranArray<i32>,
        ) -> Result<i32> {
            laed8(
                icompq, n, qsiz, d.get_data_mut(), q.get_data_mut(), ldq, indxq.get_data_mut(),
                rho, cutpnt, z.get_data_mut(), dlambda.get_data_mut(), q2.get_data_mut(), ldq2,
                w.get_data_mut(), perm.get_data_mut(), givptr, givcol.get_data_mut(),
                givnum.get_data_mut(), indxp.get_data_mut(), indx.get_data_mut(),
                $lamch(MachineParam::Eps), $lapy2,
            )
        }
    };
}

laed8_wrapper!(
    /// Real Single Precision implementation of laed8
    slaed8,
    f32,
    slamch,
    slapy2
);
laed8_wrapper!(
    /// Real Double Precision implementation of laed8
    dlaed8,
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

/// The kernel on flat slices; returns `k` (and updates `givptr`).
pub(crate) fn laed8<R: RealScalar>(
    icompq: i32,
    n: i32,
    qsiz: i32,
    d: &mut [R],
    q: &mut [R],
    ldq: i32,
    indxq: &mut [i32],
    rho: &mut R,
    cutpnt: i32,
    z: &mut [R],
    dlambda: &mut [R],
    q2: &mut [R],
    ldq2: i32,
    w: &mut [R],
    perm: &mut [i32],
    givptr: &mut i32,
    givcol: &mut [i32],
    givnum: &mut [R],
    indxp: &mut [i32],
    indx: &mut [i32],
    eps: R,
    lapy2: fn(R, R) -> R,
) -> Result<i32> {
    if !(0..=1).contains(&icompq) {
        return Err(LapackError::invalid_argument(1, "ICOMPQ must be 0 or 1"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if icompq == 1 && qsiz < n {
        return Err(LapackError::invalid_argument(4, "QSIZ must be at least N"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDQ must be at least max(1, N)",
        ));
    }
    if cutpnt < 1.min(n) || cutpnt > n {
        return Err(LapackError::invalid_argument(10, "CUTPNT is out of range"));
    }
    if ldq2 < 1.max(n) {
        return Err(LapackError::invalid_argument(
            14,
            "LDQ2 must be at least max(1, N)",
        ));
    }
    laed8_core(
        icompq, n, qsiz, d, q, ldq, indxq, rho, cutpnt, z, dlambda, q2, ldq2, w, perm, givptr,
        givcol, givnum, indxp, indx, eps, lapy2,
    )
}

/// The computation after argument validation (shared with `laed8_br`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn laed8_core<R: RealScalar>(
    icompq: i32,
    n: i32,
    qsiz: i32,
    d: &mut [R],
    q: &mut [R],
    ldq: i32,
    indxq: &mut [i32],
    rho: &mut R,
    cutpnt: i32,
    z: &mut [R],
    dlambda: &mut [R],
    q2: &mut [R],
    ldq2: i32,
    w: &mut [R],
    perm: &mut [i32],
    givptr: &mut i32,
    givcol: &mut [i32],
    givnum: &mut [R],
    indxp: &mut [i32],
    indx: &mut [i32],
    eps: R,
    lapy2: fn(R, R) -> R,
) -> Result<i32> {
    *givptr = 0;
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let eight = two * two * two;
    let (nu, n1u, ld, ld2, qs) = (
        n as usize,
        cutpnt as usize,
        ldq as usize,
        ldq2 as usize,
        qsiz as usize,
    );
    let n2 = nu - n1u;
    let n1p1 = n1u + 1;
    if *rho < zero {
        for v in &mut z[n1u..nu] {
            *v = -one * *v;
        }
    }
    // Normalize z so that norm(z) = 1
    let t = one / two.sqrt();
    for j in 1..=nu {
        indx[j - 1] = j as i32;
    }
    for v in &mut z[..nu] {
        *v = t * *v;
    }
    *rho = (two * *rho).abs();
    // Sort the eigenvalues into increasing order
    for i in (cutpnt as usize + 1)..=nu {
        indxq[i - 1] += cutpnt;
    }
    for i in 1..=nu {
        dlambda[i - 1] = d[(indxq[i - 1] - 1) as usize];
        w[i - 1] = z[(indxq[i - 1] - 1) as usize];
    }
    lamrg_slices(cutpnt, n - cutpnt, &dlambda[..nu], 1, 1, &mut indx[..nu]);
    for i in 1..=nu {
        d[i - 1] = dlambda[(indx[i - 1] - 1) as usize];
        z[i - 1] = w[(indx[i - 1] - 1) as usize];
    }
    // Calculate the allowable deflation tolerance
    let imax = idamax(&z[..nu]);
    let jmax = idamax(&d[..nu]);
    let tol = eight * eps * d[jmax - 1].abs();

    // If the rank-1 modifier is small enough, no more needs to be done
    // except to reorganize Q so that its columns correspond with the
    // elements in D.
    if *rho * z[imax - 1].abs() <= tol {
        if icompq == 0 {
            for j in 1..=nu {
                perm[j - 1] = indxq[(indx[j - 1] - 1) as usize];
            }
        } else {
            for j in 1..=nu {
                perm[j - 1] = indxq[(indx[j - 1] - 1) as usize];
                let src = (perm[j - 1] as usize - 1) * ld;
                q2[(j - 1) * ld2..(j - 1) * ld2 + qs].copy_from_slice(&q[src..src + qs]);
            }
            for j in 0..nu {
                q[j * ld..j * ld + qs].copy_from_slice(&q2[j * ld2..j * ld2 + qs]);
            }
        }
        return Ok(0);
    }

    // If there are multiple eigenvalues then the problem deflates. Here the
    // number of equal eigenvalues are found. As each equal eigenvalue is
    // found, an elementary reflector is computed to rotate the corresponding
    // eigensubspace so that the corresponding components of Z are zero in
    // this new basis.
    let mut k = 0usize;
    let mut k2 = nu + 1;
    let mut jlam = 0usize;
    let mut j = 1usize;
    let mut started = false;
    while j <= nu {
        if *rho * z[j - 1].abs() <= tol {
            // Deflate due to small z component.
            k2 -= 1;
            indxp[k2 - 1] = j as i32;
            if j == nu {
                break;
            }
            j += 1;
        } else {
            jlam = j;
            started = true;
            break;
        }
    }
    if started {
        loop {
            j += 1;
            if j > nu {
                break;
            }
            if *rho * z[j - 1].abs() <= tol {
                // Deflate due to small z component.
                k2 -= 1;
                indxp[k2 - 1] = j as i32;
            } else {
                // Check if eigenvalues are close enough to allow deflation.
                let mut s = z[jlam - 1];
                let mut c = z[j - 1];
                // Find sqrt(a**2+b**2) without overflow or destructive underflow.
                let tau = lapy2(c, s);
                let t = d[j - 1] - d[jlam - 1];
                c = c / tau;
                s = -s / tau;
                if (t * c * s).abs() <= tol {
                    // Deflation is possible.
                    z[j - 1] = tau;
                    z[jlam - 1] = zero;
                    // Record the appropriate Givens rotation
                    *givptr += 1;
                    let gp = *givptr as usize;
                    let ci = indxq[(indx[jlam - 1] - 1) as usize];
                    let cj = indxq[(indx[j - 1] - 1) as usize];
                    givcol[2 * (gp - 1)] = ci;
                    givcol[2 * (gp - 1) + 1] = cj;
                    givnum[2 * (gp - 1)] = c;
                    givnum[2 * (gp - 1) + 1] = s;
                    if icompq == 1 {
                        let (cx, cy) = ((ci as usize - 1) * ld, (cj as usize - 1) * ld);
                        for r in 0..qs {
                            let xv = q[cx + r];
                            let yv = q[cy + r];
                            let temp = c * xv + s * yv;
                            q[cy + r] = c * yv - s * xv;
                            q[cx + r] = temp;
                        }
                    }
                    let t2 = d[jlam - 1] * c * c + d[j - 1] * s * s;
                    d[j - 1] = d[jlam - 1] * s * s + d[j - 1] * c * c;
                    d[jlam - 1] = t2;
                    k2 -= 1;
                    let mut i = 1usize;
                    loop {
                        if k2 + i <= nu {
                            if d[jlam - 1] < d[(indxp[k2 + i - 1] - 1) as usize] {
                                indxp[k2 + i - 2] = indxp[k2 + i - 1];
                                indxp[k2 + i - 1] = jlam as i32;
                                i += 1;
                                continue;
                            }
                            indxp[k2 + i - 2] = jlam as i32;
                        } else {
                            indxp[k2 + i - 2] = jlam as i32;
                        }
                        break;
                    }
                    jlam = j;
                } else {
                    k += 1;
                    w[k - 1] = z[jlam - 1];
                    dlambda[k - 1] = d[jlam - 1];
                    indxp[k - 1] = jlam as i32;
                    jlam = j;
                }
            }
        }
        // Record the last eigenvalue.
        k += 1;
        w[k - 1] = z[jlam - 1];
        dlambda[k - 1] = d[jlam - 1];
        indxp[k - 1] = jlam as i32;
    }

    // Sort the eigenvalues and corresponding eigenvectors into DLAMBDA and
    // Q2 respectively. The eigenvalues/vectors which were not deflated go
    // into the first K slots of DLAMBDA and Q2 respectively, while those
    // which were deflated go into the last N - K slots.
    if icompq == 0 {
        for j in 1..=nu {
            let jp = indxp[j - 1] as usize;
            dlambda[j - 1] = d[jp - 1];
            perm[j - 1] = indxq[(indx[jp - 1] - 1) as usize];
        }
    } else {
        for j in 1..=nu {
            let jp = indxp[j - 1] as usize;
            dlambda[j - 1] = d[jp - 1];
            perm[j - 1] = indxq[(indx[jp - 1] - 1) as usize];
            let src = (perm[j - 1] as usize - 1) * ld;
            q2[(j - 1) * ld2..(j - 1) * ld2 + qs].copy_from_slice(&q[src..src + qs]);
        }
    }
    // The deflated eigenvalues and their corresponding vectors go back into
    // the last N - K slots of D and Q respectively.
    if k < nu {
        if icompq == 0 {
            d[k..nu].copy_from_slice(&dlambda[k..nu]);
        } else {
            d[k..nu].copy_from_slice(&dlambda[k..nu]);
            for j in k..nu {
                q[j * ld..j * ld + qs].copy_from_slice(&q2[j * ld2..j * ld2 + qs]);
            }
        }
    }
    let _ = (n1p1, n2);
    Ok(k as i32)
}

// --------------------------------------------------------------- complex ---

use num_core::complex::Complex;

use crate::blas::rot::{csrot, zdrot};

macro_rules! claed8_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $lapy2:ident, $drot:ident) => {
        $(#[$doc])*
        ///
        /// Takes the complex eigenvector matrix `q` (`qsiz` rows) and returns
        /// `k`; always rotates and permutes the vectors.
        ///
        /// # Errors
        ///
        /// Validates `n` (reference `INFO` -2), `qsiz` (-3), `ldq` (-5),
        /// `cutpnt` (-8) and `ldq2` (-12).
        pub fn $name(
            n: i32,
            qsiz: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            d: &mut FortranArray<$r>,
            rho: &mut $r,
            cutpnt: i32,
            z: &mut FortranArray<$r>,
            dlambda: &mut FortranArray<$r>,
            q2: &mut FortranArray<$t>,
            ldq2: i32,
            w: &mut FortranArray<$r>,
            indxp: &mut FortranArray<i32>,
            indx: &mut FortranArray<i32>,
            indxq: &mut FortranArray<i32>,
            perm: &mut FortranArray<i32>,
            givptr: &mut i32,
            givcol: &mut FortranArray<i32>,
            givnum: &mut FortranArray<$r>,
        ) -> Result<i32> {
            laed8_complex(
                n, qsiz, q.get_data_mut(), ldq, d.get_data_mut(), rho, cutpnt, z.get_data_mut(),
                dlambda.get_data_mut(), q2.get_data_mut(), ldq2, w.get_data_mut(),
                indxp.get_data_mut(), indx.get_data_mut(), indxq.get_data_mut(),
                perm.get_data_mut(), givptr, givcol.get_data_mut(), givnum.get_data_mut(),
                $lamch(MachineParam::Eps), $lapy2, $drot,
            )
        }
    };
}

claed8_wrapper!(
    /// Complex Single Precision implementation of laed8
    claed8,
    Complex<f32>,
    f32,
    slamch,
    slapy2,
    csrot
);
claed8_wrapper!(
    /// Complex Double Precision implementation of laed8
    zlaed8,
    Complex<f64>,
    f64,
    dlamch,
    dlapy2,
    zdrot
);

pub(crate) fn laed8_complex<R: RealScalar, T: Scalar<Real = R> + Number>(
    n: i32,
    qsiz: i32,
    q: &mut [T],
    ldq: i32,
    d: &mut [R],
    rho: &mut R,
    cutpnt: i32,
    z: &mut [R],
    dlambda: &mut [R],
    q2: &mut [T],
    ldq2: i32,
    w: &mut [R],
    indxp: &mut [i32],
    indx: &mut [i32],
    indxq: &mut [i32],
    perm: &mut [i32],
    givptr: &mut i32,
    givcol: &mut [i32],
    givnum: &mut [R],
    eps: R,
    lapy2: fn(R, R) -> R,
    drot: fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, R, R),
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if qsiz < n {
        return Err(LapackError::invalid_argument(3, "QSIZ must be at least N"));
    }
    if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDQ must be at least max(1, N)",
        ));
    }
    if cutpnt < 1.min(n) || cutpnt > n {
        return Err(LapackError::invalid_argument(8, "CUTPNT is out of range"));
    }
    if ldq2 < 1.max(n) {
        return Err(LapackError::invalid_argument(
            12,
            "LDQ2 must be at least max(1, N)",
        ));
    }
    *givptr = 0;
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let eight = two * two * two;
    let (nu, n1u, ld, ld2, qs) = (
        n as usize,
        cutpnt as usize,
        ldq as usize,
        ldq2 as usize,
        qsiz as usize,
    );
    if *rho < zero {
        for v in &mut z[n1u..nu] {
            *v = -one * *v;
        }
    }
    let t = one / two.sqrt();
    for j in 1..=nu {
        indx[j - 1] = j as i32;
    }
    for v in &mut z[..nu] {
        *v = t * *v;
    }
    *rho = (two * *rho).abs();
    for i in (cutpnt as usize + 1)..=nu {
        indxq[i - 1] += cutpnt;
    }
    for i in 1..=nu {
        dlambda[i - 1] = d[(indxq[i - 1] - 1) as usize];
        w[i - 1] = z[(indxq[i - 1] - 1) as usize];
    }
    lamrg_slices(cutpnt, n - cutpnt, &dlambda[..nu], 1, 1, &mut indx[..nu]);
    for i in 1..=nu {
        d[i - 1] = dlambda[(indx[i - 1] - 1) as usize];
        z[i - 1] = w[(indx[i - 1] - 1) as usize];
    }
    let imax = idamax(&z[..nu]);
    let jmax = idamax(&d[..nu]);
    let tol = eight * eps * d[jmax - 1].abs();

    if *rho * z[imax - 1].abs() <= tol {
        for j in 1..=nu {
            perm[j - 1] = indxq[(indx[j - 1] - 1) as usize];
            let src = (perm[j - 1] as usize - 1) * ld;
            q2[(j - 1) * ld2..(j - 1) * ld2 + qs].copy_from_slice(&q[src..src + qs]);
        }
        for j in 0..nu {
            q[j * ld..j * ld + qs].copy_from_slice(&q2[j * ld2..j * ld2 + qs]);
        }
        return Ok(0);
    }

    let mut k = 0usize;
    let mut k2 = nu + 1;
    let mut jlam = 0usize;
    let mut j = 1usize;
    let mut started = false;
    while j <= nu {
        if *rho * z[j - 1].abs() <= tol {
            k2 -= 1;
            indxp[k2 - 1] = j as i32;
            if j == nu {
                break;
            }
            j += 1;
        } else {
            jlam = j;
            started = true;
            break;
        }
    }
    if started {
        loop {
            j += 1;
            if j > nu {
                break;
            }
            if *rho * z[j - 1].abs() <= tol {
                k2 -= 1;
                indxp[k2 - 1] = j as i32;
            } else {
                let mut s = z[jlam - 1];
                let mut c = z[j - 1];
                let tau = lapy2(c, s);
                let t = d[j - 1] - d[jlam - 1];
                c = c / tau;
                s = -s / tau;
                if (t * c * s).abs() <= tol {
                    z[j - 1] = tau;
                    z[jlam - 1] = zero;
                    *givptr += 1;
                    let gp = *givptr as usize;
                    let ci = indxq[(indx[jlam - 1] - 1) as usize];
                    let cj = indxq[(indx[j - 1] - 1) as usize];
                    givcol[2 * (gp - 1)] = ci;
                    givcol[2 * (gp - 1) + 1] = cj;
                    givnum[2 * (gp - 1)] = c;
                    givnum[2 * (gp - 1) + 1] = s;
                    {
                        let (cx, cy) = ((ci as usize - 1) * ld, (cj as usize - 1) * ld);
                        let mut xv = FortranArray::new(&q[cx..cx + qs], &[qs]);
                        let mut yv = FortranArray::new(&q[cy..cy + qs], &[qs]);
                        drot(qsiz, &mut xv, 1, &mut yv, 1, c, s);
                        q[cx..cx + qs].copy_from_slice(xv.get_data());
                        q[cy..cy + qs].copy_from_slice(yv.get_data());
                    }
                    let t2 = d[jlam - 1] * c * c + d[j - 1] * s * s;
                    d[j - 1] = d[jlam - 1] * s * s + d[j - 1] * c * c;
                    d[jlam - 1] = t2;
                    k2 -= 1;
                    let mut i = 1usize;
                    loop {
                        if k2 + i <= nu {
                            if d[jlam - 1] < d[(indxp[k2 + i - 1] - 1) as usize] {
                                indxp[k2 + i - 2] = indxp[k2 + i - 1];
                                indxp[k2 + i - 1] = jlam as i32;
                                i += 1;
                                continue;
                            }
                            indxp[k2 + i - 2] = jlam as i32;
                        } else {
                            indxp[k2 + i - 2] = jlam as i32;
                        }
                        break;
                    }
                    jlam = j;
                } else {
                    k += 1;
                    w[k - 1] = z[jlam - 1];
                    dlambda[k - 1] = d[jlam - 1];
                    indxp[k - 1] = jlam as i32;
                    jlam = j;
                }
            }
        }
        k += 1;
        w[k - 1] = z[jlam - 1];
        dlambda[k - 1] = d[jlam - 1];
        indxp[k - 1] = jlam as i32;
    }

    // Sort the eigenvalues and corresponding eigenvectors into DLAMBDA and Q2.
    for j in 1..=nu {
        let jp = indxp[j - 1] as usize;
        dlambda[j - 1] = d[jp - 1];
        perm[j - 1] = indxq[(indx[jp - 1] - 1) as usize];
        let src = (perm[j - 1] as usize - 1) * ld;
        q2[(j - 1) * ld2..(j - 1) * ld2 + qs].copy_from_slice(&q[src..src + qs]);
    }
    if k < nu {
        d[k..nu].copy_from_slice(&dlambda[k..nu]);
        for j in k..nu {
            q[j * ld..j * ld + qs].copy_from_slice(&q2[j * ld2..j * ld2 + qs]);
        }
    }
    Ok(k as i32)
}
