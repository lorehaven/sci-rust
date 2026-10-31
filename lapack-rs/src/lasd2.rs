//! Merges two sets of singular values together into a single sorted set,
//! deflating where possible, and reorders the vectors accordingly.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd2` merges the two sets of singular values together into a single
//! sorted set. Then it tries to deflate the size of the problem. There are
//! two ways in which deflation can occur: when two or more singular values
//! are close together or if there is a tiny entry in the `z` vector. For each
//! such occurrence the order of the related secular equation problem is
//! reduced by one. It is called from [`crate::lasd1`].
//!
//! # Arguments
//! - `nl`, `nr`: The row dimensions of the upper and lower blocks, `>= 1`.
//! - `sqre`: `0` if the lower block is `nr` by `nr`; `1` if it is `nr` by
//!   `nr + 1`.
//! - `d`: The singular values of the two blocks; on exit the trailing
//!   (deflated) values.
//! - `z`: `[out]` - the updating vector of dimension `m`.
//! - `alpha`, `beta`: The diagonal and off-diagonal elements of the
//!   merging row.
//! - `u`, `ldu`, `vt`, `ldvt`: The singular vector matrices of the two
//!   blocks, updated on exit.
//! - `dsigma`: `[out]` - the non-deflated singular values.
//! - `u2`, `ldu2`, `vt2`, `ldvt2`: `[out]` - the vectors of the non-deflated
//!   part, to be passed to [`crate::lasd3`].
//! - `idxp`, `idx`, `idxc`, `idxq`: Permutations; `idxq` holds the sort
//!   order of each half on entry.
//! - `coltyp`: `[out]` - the number of columns of each of the four types
//!   (at least `max(n, 4)` elements, as the reference writes four entries).
//!
//! # Returns
//! The dimension `k` of the non-deflated matrix.
//!
//! # Errors
//! Validates `nl` (1), `nr` (2), `sqre` (3), `ldu` (9), `ldvt` (11), `ldu2`
//! (14) and `ldvt2` (16). As in the reference, a bad leading dimension takes
//! precedence over a bad size argument.
//!
//! # Note
//! This function is part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::{dlamrg, slamrg};
use crate::lapy2::lapy2;

type Lamrg<R> = fn(i32, i32, &FortranArray<R>, i32, i32, &mut FortranArray<i32>);

macro_rules! lasd2_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $lamrg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            nl: i32,
            nr: i32,
            sqre: i32,
            d: &mut FortranArray<$r>,
            z: &mut FortranArray<$r>,
            alpha: $r,
            beta: $r,
            u: &mut FortranArray<$r>,
            ldu: i32,
            vt: &mut FortranArray<$r>,
            ldvt: i32,
            dsigma: &mut FortranArray<$r>,
            u2: &mut FortranArray<$r>,
            ldu2: i32,
            vt2: &mut FortranArray<$r>,
            ldvt2: i32,
            idxp: &mut FortranArray<i32>,
            idx: &mut FortranArray<i32>,
            idxc: &mut FortranArray<i32>,
            idxq: &mut FortranArray<i32>,
            coltyp: &mut FortranArray<i32>,
        ) -> Result<i32> {
            lasd2(
                nl, nr, sqre, d, z, alpha, beta, u, ldu, vt, ldvt, dsigma, u2, ldu2, vt2, ldvt2,
                idxp, idx, idxc, idxq, coltyp, $lam(MachineParam::Eps), $lamrg,
            )
        }
    };
}

lasd2_wrapper!(
    /// Real Single Precision implementation of `lasd2`
    slasd2,
    f32,
    slamch,
    slamrg
);
lasd2_wrapper!(
    /// Real Double Precision implementation of `lasd2`
    dlasd2,
    f64,
    dlamch,
    dlamrg
);

#[allow(clippy::cast_sign_loss)]
fn lasd2<R: RealScalar>(
    nl: i32,
    nr: i32,
    sqre: i32,
    d: &mut FortranArray<R>,
    z: &mut FortranArray<R>,
    alpha: R,
    beta: R,
    u: &mut FortranArray<R>,
    ldu: i32,
    vt: &mut FortranArray<R>,
    ldvt: i32,
    dsigma: &mut FortranArray<R>,
    u2: &mut FortranArray<R>,
    ldu2: i32,
    vt2: &mut FortranArray<R>,
    ldvt2: i32,
    idxp: &mut FortranArray<i32>,
    idx: &mut FortranArray<i32>,
    idxc: &mut FortranArray<i32>,
    idxq: &mut FortranArray<i32>,
    coltyp: &mut FortranArray<i32>,
    eps: R,
    lamrg: Lamrg<R>,
) -> Result<i32> {
    let n = nl + nr + 1;
    let m = n + sqre;

    if ldu < n {
        return Err(LapackError::invalid_argument(9, "LDU must be at least N"));
    }
    if ldvt < m {
        return Err(LapackError::invalid_argument(11, "LDVT must be at least M"));
    }
    if ldu2 < n {
        return Err(LapackError::invalid_argument(14, "LDU2 must be at least N"));
    }
    if ldvt2 < m {
        return Err(LapackError::invalid_argument(
            16,
            "LDVT2 must be at least M",
        ));
    }
    if nl < 1 {
        return Err(LapackError::invalid_argument(1, "NL must be at least 1"));
    }
    if nr < 1 {
        return Err(LapackError::invalid_argument(2, "NR must be at least 1"));
    }
    if !(0..=1).contains(&sqre) {
        return Err(LapackError::invalid_argument(3, "SQRE must be 0 or 1"));
    }

    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let eight = two * two * two;
    let nlp1 = nl + 1;
    let nlp2 = nl + 2;

    // Generate the first part of the vector Z; and move the singular values
    // in the first part of D one position backwards.
    let vt_nn: R = vt[(nlp1, nlp1)];
    let z1 = alpha * vt_nn;
    z[1_i32] = z1;
    for i in (1..=nl).rev() {
        let v: R = vt[(i, nlp1)];
        z[i + 1] = alpha * v;
        let di: R = d[i];
        d[i + 1] = di;
        let q: i32 = idxq[i];
        idxq[i + 1] = q + 1;
    }

    // Generate the second part of the vector Z.
    for i in nlp2..=m {
        let v: R = vt[(i, nlp2)];
        z[i] = beta * v;
    }

    // Initialize some reference arrays.
    for i in 2..=nlp1 {
        coltyp[i] = 1;
    }
    for i in nlp2..=n {
        coltyp[i] = 2;
    }

    // Sort the singular values into increasing order.
    for i in nlp2..=n {
        let q: i32 = idxq[i];
        idxq[i] = q + nlp1;
    }

    // DSIGMA, IDXC, and the first column of U2 are used as storage space.
    for i in 2..=n {
        let q: i32 = idxq[i];
        dsigma[i] = d[q];
        u2[(i, 1_i32)] = z[q];
        idxc[i] = coltyp[q];
    }

    {
        let len = (n - 1) as usize;
        let win = FortranArray::new(&dsigma.get_data()[1..=len], &[len]);
        let mut idxw = FortranArray::new(&idx.get_data()[1..=len], &[len]);
        lamrg(nl, nr, &win, 1, 1, &mut idxw);
        idx.get_data_mut()[1..=len].copy_from_slice(idxw.get_data());
    }

    for i in 2..=n {
        let idxi = 1 + idx[i];
        d[i] = dsigma[idxi];
        z[i] = u2[(idxi, 1_i32)];
        coltyp[i] = idxc[idxi];
    }

    // Calculate the allowable deflation tolerance.
    let mut tol = alpha.abs().gmax(beta.abs());
    let dn: R = d[n];
    tol = eight * eight * eps * dn.abs().gmax(tol);

    // There are 2 kinds of deflation -- first a value in the z-vector is
    // small, second two (or more) singular values are very close together
    // (their difference is small).
    //
    // If the value in the z-vector is small, we simply permute the array so
    // that the corresponding singular value is moved to the end.
    //
    // If two values in the D-vector are close, we perform a two-sided
    // rotation designed to make one of the corresponding z-vector entries
    // zero, and then permute the array so that the deflated singular value is
    // moved to the end.
    //
    // If there are multiple singular values then the problem deflates. Here
    // the number of equal singular values are found. As each equal singular
    // value is found, an elementary reflector is computed to rotate the
    // corresponding singular subspace so that the corresponding components of
    // Z are zero in this new basis.
    let mut k = 1;
    let mut k2 = n + 1;
    let mut c = zero;
    let mut s = zero;
    let mut all_small = false;
    let mut jprev = 0;
    for j in 2..=n {
        let zj: R = z[j];
        if zj.abs() <= tol {
            // Deflate due to small z component.
            k2 -= 1;
            idxp[k2] = j;
            coltyp[j] = 4;
            if j == n {
                all_small = true;
                break;
            }
        } else {
            jprev = j;
            break;
        }
    }
    if !all_small {
        let mut j = jprev;
        loop {
            j += 1;
            if j > n {
                break;
            }
            let zj: R = z[j];
            if zj.abs() <= tol {
                // Deflate due to small z component.
                k2 -= 1;
                idxp[k2] = j;
                coltyp[j] = 4;
            } else {
                // Check if singular values are close enough to allow
                // deflation.
                let (dj, djp): (R, R) = (d[j], d[jprev]);
                if (dj - djp) <= tol {
                    // Deflation is possible.
                    s = z[jprev];
                    c = z[j];

                    // Find sqrt(a**2+b**2) without overflow or destructive
                    // underflow.
                    let tau = lapy2(c, s);
                    c /= tau;
                    s = -s / tau;
                    z[j] = tau;
                    z[jprev] = zero;

                    // Apply back the Givens rotation to the left and right
                    // singular vector matrices.
                    let q1: i32 = idx[jprev];
                    let mut idxjp: i32 = idxq[q1 + 1];
                    let q2: i32 = idx[j];
                    let mut idxj: i32 = idxq[q2 + 1];
                    if idxjp <= nlp1 {
                        idxjp -= 1;
                    }
                    if idxj <= nlp1 {
                        idxj -= 1;
                    }
                    // DROT( N, U( 1, IDXJP ), 1, U( 1, IDXJ ), 1, C, S )
                    for i in 1..=n {
                        let (x, y): (R, R) = (u[(i, idxjp)], u[(i, idxj)]);
                        u[(i, idxjp)] = c * x + s * y;
                        u[(i, idxj)] = c * y - s * x;
                    }
                    // DROT( M, VT( IDXJP, 1 ), LDVT, VT( IDXJ, 1 ), LDVT, C, S )
                    for i in 1..=m {
                        let (x, y): (R, R) = (vt[(idxjp, i)], vt[(idxj, i)]);
                        vt[(idxjp, i)] = c * x + s * y;
                        vt[(idxj, i)] = c * y - s * x;
                    }
                    let (cj, cjp): (i32, i32) = (coltyp[j], coltyp[jprev]);
                    if cj != cjp {
                        coltyp[j] = 3;
                    }
                    coltyp[jprev] = 4;
                    k2 -= 1;
                    for jp in jprev..j {
                        idxp[k2 + j - 1 - jp] = jp;
                    }
                } else {
                    k += 1;
                    u2[(k, 1_i32)] = z[jprev];
                    dsigma[k] = d[jprev];
                    idxp[k] = jprev;
                }
                jprev = j;
            }
        }

        // Record the last singular value.
        k += 1;
        u2[(k, 1_i32)] = z[jprev];
        dsigma[k] = d[jprev];
        idxp[k] = jprev;
    }

    // Count up the total number of the various types of columns, then form a
    // permutation which positions the four column types into four groups of
    // uniform structure (although one or more of these groups may be empty).
    let mut ctot = [0_i32; 4];
    for j in 2..=n {
        let ct: i32 = coltyp[j];
        ctot[(ct - 1) as usize] += 1;
    }

    // PSM(*) = Position in SubMatrix (of types 1 through 4).
    let mut psm = [0_i32; 4];
    psm[0] = 2;
    psm[1] = 2 + ctot[0];
    psm[2] = psm[1] + ctot[1];
    psm[3] = psm[2] + ctot[2];

    // Fill out the IDXC array so that the permutation which it induces will
    // place all type-1 columns first, all type-2 columns next, then all
    // type-3's, and finally all type-4's, starting from the second column.
    // This applies similarly to the rows of VT.
    for j in 2..=n {
        let jp: i32 = idxp[j];
        let ct: i32 = coltyp[jp];
        idxc[psm[(ct - 1) as usize]] = j;
        psm[(ct - 1) as usize] += 1;
    }

    // Sort the singular values and corresponding singular vectors into
    // DSIGMA, U2, and VT2 respectively. The singular values/vectors which
    // were not deflated go into the first K slots of DSIGMA, U2, and VT2
    // respectively, while those which were deflated go into the last N - K
    // slots, except that the first column/row will be treated separately.
    for j in 2..=n {
        let jp: i32 = idxp[j];
        dsigma[j] = d[jp];
        let c1: i32 = idxc[j];
        let c2: i32 = idxp[c1];
        let c3: i32 = idx[c2];
        let mut idxj: i32 = idxq[c3 + 1];
        if idxj <= nlp1 {
            idxj -= 1;
        }
        for i in 1..=n {
            let v: R = u[(i, idxj)];
            u2[(i, j)] = v;
        }
        for i in 1..=m {
            let v: R = vt[(idxj, i)];
            vt2[(j, i)] = v;
        }
    }

    // Determine DSIGMA(1), DSIGMA(2) and Z(1).
    dsigma[1_i32] = zero;
    let hlftol = tol / two;
    let ds2: R = dsigma[2_i32];
    if ds2.abs() <= hlftol {
        dsigma[2_i32] = hlftol;
    }
    if m > n {
        let zm: R = z[m];
        let z1v = lapy2(z1, zm);
        z[1_i32] = z1v;
        if z1v <= tol {
            c = one;
            s = zero;
            z[1_i32] = tol;
        } else {
            c = z1 / z1v;
            s = zm / z1v;
        }
    } else if z1.abs() <= tol {
        z[1_i32] = tol;
    } else {
        z[1_i32] = z1;
    }

    // Move the rest of the updating row to Z.
    for i in 0..(k - 1) {
        let v: R = u2[(2 + i, 1_i32)];
        z[2 + i] = v;
    }

    // Determine the first column of U2, the first row of VT2 and the last row
    // of VT.
    for i in 1..=n {
        u2[(i, 1_i32)] = zero;
    }
    u2[(nlp1, 1_i32)] = one;
    if m > n {
        for i in 1..=nlp1 {
            let v: R = vt[(nlp1, i)];
            vt[(m, i)] = -(s * v);
            vt2[(1_i32, i)] = c * v;
        }
        for i in nlp2..=m {
            let v: R = vt[(m, i)];
            vt2[(1_i32, i)] = s * v;
            vt[(m, i)] = c * v;
        }
    } else {
        for i in 1..=m {
            let v: R = vt[(nlp1, i)];
            vt2[(1_i32, i)] = v;
        }
    }
    if m > n {
        for i in 1..=m {
            let v: R = vt[(m, i)];
            vt2[(m, i)] = v;
        }
    }

    // The deflated singular values and their corresponding vectors go into
    // the back of D, U, and V respectively.
    if n > k {
        for i in 0..(n - k) {
            let v: R = dsigma[k + 1 + i];
            d[k + 1 + i] = v;
        }
        for jj in (k + 1)..=n {
            for i in 1..=n {
                let v: R = u2[(i, jj)];
                u[(i, jj)] = v;
            }
        }
        for j in 1..=m {
            for i in (k + 1)..=n {
                let v: R = vt2[(i, j)];
                vt[(i, j)] = v;
            }
        }
    }

    // Copy CTOT into COLTYP for referencing in DLASD3.
    for j in 1..=4 {
        coltyp[j] = ctot[(j - 1) as usize];
    }
    Ok(k)
}
