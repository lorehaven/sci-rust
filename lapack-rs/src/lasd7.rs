//! Merges two sets of singular values together into a single sorted set,
//! deflating where possible, for the divide-and-conquer SVD.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd7` merges the two sets of singular values together into a single
//! sorted set. Then it tries to deflate the size of the problem. There are
//! two ways in which deflation can occur: when two or more singular values
//! are close together or if there is a tiny entry in the `z` vector. For each
//! such occurrence the order of the related secular equation problem is
//! reduced by one. It is called from [`crate::lasd6`].
//!
//! # Arguments
//! - `icompq`: `0` computes the singular values only; `1` also keeps track
//!   of the Givens rotations and the permutation for the vectors.
//! - `nl`, `nr`: The row dimensions of the upper and lower blocks, `>= 1`.
//! - `sqre`: `0` if the lower block is `nr` by `nr`; `1` if it is `nr` by
//!   `nr + 1`.
//! - `k`: `[out]` - the dimension of the non-deflated matrix.
//! - `d`, `z`, `zw`, `vf`, `vfw`, `vl`, `vlw`: the singular values and the
//!   vectors being merged and their scratch copies, as in the reference.
//! - `alpha`, `beta`: The diagonal and off-diagonal elements of the
//!   merging row.
//! - `dsigma`: `[out]` - the non-deflated singular values.
//! - `idx`, `idxp`, `idxq`: Permutations used to sort (`idxq` is the sort
//!   order of each half on entry).
//! - `perm`, `givptr`, `givcol`, `ldgcol`, `givnum`, `ldgnum`, `c`, `s`:
//!   `[out]` - the permutation and Givens rotations applied to the
//!   deflated vectors (only when `icompq == 1`), and the rotation for a
//!   rectangular lower block.
//!
//! # Errors
//! Validates `icompq` (1), `nl` (2), `nr` (3), `sqre` (4), `ldgcol` (22) and
//! `ldgnum` (24).
//!
//! # Note
//! The reference's `GO TO` web (labels 60-100) is translated as a scan for the
//! first non-negligible `z`, then a single deflation loop. `DROT` on single
//! elements, `DCOPY` and `DLAMRG` on array sections are written out directly
//! or through temporaries. This function is part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::{dlamrg, slamrg};
use crate::lapy2::lapy2;

type Lamrg<R> = fn(i32, i32, &FortranArray<R>, i32, i32, &mut FortranArray<i32>);

/// Outputs of `lasd7` that are scalars in the reference.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lasd7Out<R> {
    /// The dimension of the non-deflated matrix.
    pub k: i32,
    /// The number of Givens rotations stored (when `icompq == 1`).
    pub givptr: i32,
    /// Cosine of the last rotation computed.
    pub c: R,
    /// Sine of the last rotation computed.
    pub s: R,
    /// Whether `c` and `s` were assigned (the reference leaves them
    /// untouched when no rotation is applied and `sqre == 0`).
    pub cs_set: bool,
}

macro_rules! lasd7_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $lamrg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            icompq: i32,
            nl: i32,
            nr: i32,
            sqre: i32,
            d: &mut FortranArray<$r>,
            z: &mut FortranArray<$r>,
            zw: &mut FortranArray<$r>,
            vf: &mut FortranArray<$r>,
            vfw: &mut FortranArray<$r>,
            vl: &mut FortranArray<$r>,
            vlw: &mut FortranArray<$r>,
            alpha: $r,
            beta: $r,
            dsigma: &mut FortranArray<$r>,
            idx: &mut FortranArray<i32>,
            idxp: &mut FortranArray<i32>,
            idxq: &mut FortranArray<i32>,
            perm: &mut FortranArray<i32>,
            givcol: &mut FortranArray<i32>,
            ldgcol: i32,
            givnum: &mut FortranArray<$r>,
            ldgnum: i32,
        ) -> Result<Lasd7Out<$r>> {
            lasd7(
                icompq, nl, nr, sqre, d, z, zw, vf, vfw, vl, vlw, alpha, beta, dsigma, idx, idxp, idxq,
                perm, givcol, ldgcol, givnum, ldgnum, $lam(MachineParam::Eps), $lamrg,
            )
        }
    };
}

lasd7_wrapper!(
    /// Real Single Precision implementation of `lasd7`
    slasd7,
    f32,
    slamch,
    slamrg
);
lasd7_wrapper!(
    /// Real Double Precision implementation of `lasd7`
    dlasd7,
    f64,
    dlamch,
    dlamrg
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::many_single_char_names,
    clippy::cast_sign_loss
)]
fn lasd7<R: RealScalar>(
    icompq: i32,
    nl: i32,
    nr: i32,
    sqre: i32,
    d: &mut FortranArray<R>,
    z: &mut FortranArray<R>,
    zw: &mut FortranArray<R>,
    vf: &mut FortranArray<R>,
    vfw: &mut FortranArray<R>,
    vl: &mut FortranArray<R>,
    vlw: &mut FortranArray<R>,
    alpha: R,
    beta: R,
    dsigma: &mut FortranArray<R>,
    idx: &mut FortranArray<i32>,
    idxp: &mut FortranArray<i32>,
    idxq: &mut FortranArray<i32>,
    perm: &mut FortranArray<i32>,
    givcol: &mut FortranArray<i32>,
    ldgcol: i32,
    givnum: &mut FortranArray<R>,
    ldgnum: i32,
    eps: R,
    lamrg: Lamrg<R>,
) -> Result<Lasd7Out<R>> {
    let n = nl + nr + 1;
    let m = n + sqre;

    // Test the input parameters.
    if !(0..=1).contains(&icompq) {
        return Err(LapackError::invalid_argument(1, "ICOMPQ must be 0 or 1"));
    }
    if nl < 1 {
        return Err(LapackError::invalid_argument(2, "NL must be at least 1"));
    }
    if nr < 1 {
        return Err(LapackError::invalid_argument(3, "NR must be at least 1"));
    }
    if !(0..=1).contains(&sqre) {
        return Err(LapackError::invalid_argument(4, "SQRE must be 0 or 1"));
    }
    if ldgcol < n {
        return Err(LapackError::invalid_argument(
            22,
            "LDGCOL must be at least N",
        ));
    }
    if ldgnum < n {
        return Err(LapackError::invalid_argument(
            24,
            "LDGNUM must be at least N",
        ));
    }

    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let eight = two * two * two;
    let nlp1 = nl + 1;
    let nlp2 = nl + 2;
    let mut givptr = 0;

    // Generate the first part of the vector Z and move the singular values
    // in the first part of D one position backwards.
    let vlnlp1: R = vl[nlp1];
    let z1 = alpha * vlnlp1;
    vl[nlp1] = zero;
    let mut tau: R = vf[nlp1];
    for i in (1..=nl).rev() {
        let vli: R = vl[i];
        z[i + 1] = alpha * vli;
        vl[i] = zero;
        let vfi: R = vf[i];
        vf[i + 1] = vfi;
        let di: R = d[i];
        d[i + 1] = di;
        let q: i32 = idxq[i];
        idxq[i + 1] = q + 1;
    }
    vf[1_i32] = tau;

    // Generate the second part of the vector Z.
    for i in nlp2..=m {
        let vfi: R = vf[i];
        z[i] = beta * vfi;
        vf[i] = zero;
    }

    // Sort the singular values into increasing order.
    for i in nlp2..=n {
        let q: i32 = idxq[i];
        idxq[i] = q + nlp1;
    }

    // DSIGMA, IDXC, IDXC, and the first column of U2 are used as storage
    // space.
    for i in 2..=n {
        let q: i32 = idxq[i];
        dsigma[i] = d[q];
        zw[i] = z[q];
        vfw[i] = vf[q];
        vlw[i] = vl[q];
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
        z[i] = zw[idxi];
        vf[i] = vfw[idxi];
        vl[i] = vlw[idxi];
    }

    // Calculate the allowable deflation tolerance.
    let (zal, zbe) = (alpha.abs(), beta.abs());
    let mut tol = zal.max(zbe);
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
    let mut cs_set = false;
    let mut s = zero;
    let mut go_100 = false;
    let mut jprev = 0;
    for j in 2..=n {
        let zj: R = z[j];
        if zj.abs() <= tol {
            // Deflate due to small z component.
            k2 -= 1;
            idxp[k2] = j;
            if j == n {
                go_100 = true;
                break;
            }
        } else {
            jprev = j;
            break;
        }
    }
    if !go_100 {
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
                    tau = lapy2(c, s);
                    z[j] = tau;
                    z[jprev] = zero;
                    c /= tau;
                    s = -s / tau;
                    cs_set = true;

                    // Record the appropriate Givens rotation.
                    if icompq == 1 {
                        givptr += 1;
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
                        givcol[(givptr, 2_i32)] = idxjp;
                        givcol[(givptr, 1_i32)] = idxj;
                        givnum[(givptr, 2_i32)] = c;
                        givnum[(givptr, 1_i32)] = s;
                    }
                    // DROT( 1, VF( JPREV ), 1, VF( J ), 1, C, S )
                    let (x, y): (R, R) = (vf[jprev], vf[j]);
                    vf[jprev] = c * x + s * y;
                    vf[j] = c * y - s * x;
                    // DROT( 1, VL( JPREV ), 1, VL( J ), 1, C, S )
                    let (x, y): (R, R) = (vl[jprev], vl[j]);
                    vl[jprev] = c * x + s * y;
                    vl[j] = c * y - s * x;
                    k2 -= 1;
                    for jp in jprev..j {
                        idxp[k2 + j - 1 - jp] = jp;
                    }
                } else {
                    k += 1;
                    zw[k] = z[jprev];
                    dsigma[k] = d[jprev];
                    idxp[k] = jprev;
                }
                jprev = j;
            }
        }

        // Record the last singular value.
        k += 1;
        zw[k] = z[jprev];
        dsigma[k] = d[jprev];
        idxp[k] = jprev;
    }

    // Sort the singular values into DSIGMA. The singular values which were
    // not deflated go into the first K slots of DSIGMA, except that DSIGMA(1)
    // is treated separately. The deflated singular values go into the last
    // N-K slots, except that DSIGMA(1) is treated separately.
    for j in 2..=n {
        let jp: i32 = idxp[j];
        dsigma[j] = d[jp];
        vfw[j] = vf[jp];
        vlw[j] = vl[jp];
    }
    if icompq == 1 {
        for j in 2..=n {
            let jp: i32 = idxp[j];
            let q1: i32 = idx[jp];
            let mut p: i32 = idxq[q1 + 1];
            if p <= nlp1 {
                p -= 1;
            }
            perm[j] = p;
        }
    }

    // The deflated singular values go back into the last N-K slots of D.
    for i in 0..(n - k) {
        let v: R = dsigma[k + 1 + i];
        d[k + 1 + i] = v;
    }

    // Determine DSIGMA(1), DSIGMA(2), Z(1), VF(1), VL(1), VF(M), and VL(M).
    dsigma[1_i32] = zero;
    let hlftol = tol / two;
    let ds2: R = dsigma[2_i32];
    if ds2.abs() <= hlftol {
        dsigma[2_i32] = hlftol;
    }
    if m > n {
        cs_set = true;
        let zm: R = z[m];
        let z1v = lapy2(z1, zm);
        z[1_i32] = z1v;
        if z1v <= tol {
            c = one;
            s = zero;
            z[1_i32] = tol;
        } else {
            c = z1 / z1v;
            s = -zm / z1v;
        }
        // DROT( 1, VF( M ), 1, VF( 1 ), 1, C, S )
        let (x, y): (R, R) = (vf[m], vf[1_i32]);
        vf[m] = c * x + s * y;
        vf[1_i32] = c * y - s * x;
        // DROT( 1, VL( M ), 1, VL( 1 ), 1, C, S )
        let (x, y): (R, R) = (vl[m], vl[1_i32]);
        vl[m] = c * x + s * y;
        vl[1_i32] = c * y - s * x;
    } else if z1.abs() <= tol {
        z[1_i32] = tol;
    } else {
        z[1_i32] = z1;
    }

    // Restore Z, VF, and VL.
    for i in 0..(k - 1) {
        let v: R = zw[2 + i];
        z[2 + i] = v;
    }
    for i in 0..(n - 1) {
        let (a, b): (R, R) = (vfw[2 + i], vlw[2 + i]);
        vf[2 + i] = a;
        vl[2 + i] = b;
    }
    Ok(Lasd7Out {
        k,
        givptr,
        c,
        s,
        cs_set,
    })
}
