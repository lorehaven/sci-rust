//! Computes the SVD of an updated upper bidiagonal matrix obtained by merging
//! two smaller ones by appending a row.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd6` computes the SVD of an updated upper bidiagonal matrix `B`
//! obtained by merging two smaller ones by appending a row. This routine is
//! used only for the problem which requires all singular values and
//! optionally singular vector matrices in factored form. `B` is an `n` by `m`
//! matrix with `n = nl + nr + 1` and `m = n + sqre`. A related subroutine,
//! [`crate::lasd1`], handles the case in which all singular values and
//! singular vectors of the bidiagonal matrix are desired.
//!
//! The matrix is first scaled by its largest entry, the two sorted halves are
//! merged and deflated by [`crate::lasd7`], the secular equation is solved by
//! [`crate::lasd8`] and the result scaled back and sorted into `idxq`.
//!
//! # Arguments
//! - `icompq`: `0` computes the singular values only; `1` also computes the
//!   singular vectors in factored form (`perm`, `givcol`, `givnum`,
//!   `poles`, `difl`, `difr`, `z`).
//! - `nl`, `nr`: The row dimensions of the upper and lower blocks, `>= 1`.
//! - `sqre`: `0` if the lower block is `nr` by `nr`; `1` if it is `nr` by
//!   `nr + 1`.
//! - `d`: The singular values of the two blocks on entry, the merged and
//!   sorted values on exit.
//! - `vf`, `vl`: The first/last components of the singular vectors of the
//!   two blocks, updated on exit.
//! - `alpha`, `beta`: `[in/out]` - the diagonal and off-diagonal elements of
//!   the merging row; scaled in place by the largest entry, as in the
//!   reference.
//! - `idxq`: The sort order of each half on entry, of the merged set on exit.
//! - `perm`, `givcol`, `ldgcol`, `givnum`, `ldgnum`, `poles`, `difl`, `difr`,
//!   `z`: Outputs describing the factored singular vectors.
//! - `work`: Real workspace of dimension `4*m + n`.
//! - `iwork`: Integer workspace of dimension `3*n`.
//!
//! # Returns
//! A [`Lasd6Out`]; `info > 0` means the singular value computation in
//! [`crate::lasd8`] failed to converge (a numerical outcome).
//!
//! # Errors
//! Validates `icompq` (1), `nl` (2), `nr` (3), `sqre` (4), `ldgcol` (13) and
//! `ldgnum` (15).
//!
//! # Note
//! The reference passes sections of `work` and `iwork` to [`crate::lasd7`] and
//! [`crate::lasd8`]; each is copied out and back. A zero scale factor skips
//! the scalings (the reference's `lascl` then rejects its argument).
//! This function is part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::{dlamrg, slamrg};
use crate::lascl::scale_range;
use crate::lasd7::{Lasd7Out, dlasd7, slasd7};
use crate::lasd8::{dlasd8, slasd8};

/// Scalar outputs of `lasd6`.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lasd6Out<R> {
    /// The dimension of the non-deflated matrix.
    pub k: i32,
    /// The number of Givens rotations stored (when `icompq == 1`).
    pub givptr: i32,
    /// Cosine of the last rotation computed.
    pub c: R,
    /// Sine of the last rotation computed.
    pub s: R,
    /// Whether `c` and `s` were assigned (see [`Lasd7Out::cs_set`]).
    pub cs_set: bool,
    /// `0` on success; positive if `lasd8` failed to converge.
    pub info: i32,
}

type Lasd7Fn<R> = fn(
    i32,
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    R,
    R,
    &mut FortranArray<R>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    i32,
    &mut FortranArray<R>,
    i32,
) -> Result<Lasd7Out<R>>;

type Lasd8Fn<R> = fn(
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &FortranArray<R>,
    &mut FortranArray<R>,
) -> Result<i32>;

type Lamrg<R> = fn(i32, i32, &FortranArray<R>, i32, i32, &mut FortranArray<i32>);

struct Kit<R: RealScalar> {
    safmin: R,
    lasd7: Lasd7Fn<R>,
    lasd8: Lasd8Fn<R>,
    lamrg: Lamrg<R>,
}

macro_rules! lasd6_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $lasd7:ident, $lasd8:ident, $lamrg:ident) => {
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
            vf: &mut FortranArray<$r>,
            vl: &mut FortranArray<$r>,
            alpha: &mut $r,
            beta: &mut $r,
            idxq: &mut FortranArray<i32>,
            perm: &mut FortranArray<i32>,
            givcol: &mut FortranArray<i32>,
            ldgcol: i32,
            givnum: &mut FortranArray<$r>,
            ldgnum: i32,
            poles: &mut FortranArray<$r>,
            difl: &mut FortranArray<$r>,
            difr: &mut FortranArray<$r>,
            z: &mut FortranArray<$r>,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<Lasd6Out<$r>> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                lasd7: $lasd7,
                lasd8: $lasd8,
                lamrg: $lamrg,
            };
            lasd6(
                icompq, nl, nr, sqre, d, vf, vl, alpha, beta, idxq, perm, givcol, ldgcol, givnum,
                ldgnum, poles, difl, difr, z, work, iwork, &kit,
            )
        }
    };
}

lasd6_wrapper!(
    /// Real Single Precision implementation of `lasd6`
    slasd6,
    f32,
    slamch,
    slasd7,
    slasd8,
    slamrg
);
lasd6_wrapper!(
    /// Real Double Precision implementation of `lasd6`
    dlasd6,
    f64,
    dlamch,
    dlasd7,
    dlasd8,
    dlamrg
);

/// Copy of `len` entries of `x` from 0-based `start` as an array.
fn win<T: Number>(x: &[T], start: usize, len: usize) -> FortranArray<T> {
    FortranArray::new(&x[start..start + len], &[len])
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn lasd6<R: RealScalar>(
    icompq: i32,
    nl: i32,
    nr: i32,
    sqre: i32,
    d: &mut FortranArray<R>,
    vf: &mut FortranArray<R>,
    vl: &mut FortranArray<R>,
    alpha: &mut R,
    beta: &mut R,
    idxq: &mut FortranArray<i32>,
    perm: &mut FortranArray<i32>,
    givcol: &mut FortranArray<i32>,
    ldgcol: i32,
    givnum: &mut FortranArray<R>,
    ldgnum: i32,
    poles: &mut FortranArray<R>,
    difl: &mut FortranArray<R>,
    difr: &mut FortranArray<R>,
    z: &mut FortranArray<R>,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    kit: &Kit<R>,
) -> Result<Lasd6Out<R>> {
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
            13,
            "LDGCOL must be at least N",
        ));
    }
    if ldgnum < n {
        return Err(LapackError::invalid_argument(
            15,
            "LDGNUM must be at least N",
        ));
    }

    let (zero, one) = (R::zero(), R::one());
    let (nu, mu) = (n as usize, m as usize);

    // Book-keeping (0-based offsets into WORK and IWORK).
    let isigma = 0;
    let iw = isigma + nu;
    let ivfw = iw + mu;
    let ivlw = ivfw + mu;
    let idx = 0;
    let idxp = idx + 2 * nu;

    // Scale.
    let mut orgnrm = alpha.abs().gmax(beta.abs());
    d[nl + 1] = zero;
    for i in 1..=n {
        let di: R = d[i];
        if di.abs() > orgnrm {
            orgnrm = di.abs();
        }
    }
    let scalable = orgnrm != zero && !orgnrm.is_nan();
    if scalable {
        scale_range(d, 1, n, orgnrm, one, kit.safmin);
    }
    *alpha /= orgnrm;
    *beta /= orgnrm;

    // Sort and Deflate singular values.
    let mut sigma_w = win(work.get_data(), isigma, nu);
    let mut zw_w = win(work.get_data(), iw, nu);
    let mut vfw_w = win(work.get_data(), ivfw, nu);
    let mut vlw_w = win(work.get_data(), ivlw, nu);
    let mut idx_w = win(iwork.get_data(), idx, nu);
    let mut idxp_w = win(iwork.get_data(), idxp, nu);
    let out7 = (kit.lasd7)(
        icompq,
        nl,
        nr,
        sqre,
        d,
        z,
        &mut zw_w,
        vf,
        &mut vfw_w,
        vl,
        &mut vlw_w,
        *alpha,
        *beta,
        &mut sigma_w,
        &mut idx_w,
        &mut idxp_w,
        idxq,
        perm,
        givcol,
        ldgcol,
        givnum,
        ldgnum,
    )?;
    work.get_data_mut()[isigma..isigma + nu].copy_from_slice(sigma_w.get_data());
    work.get_data_mut()[iw..iw + nu].copy_from_slice(zw_w.get_data());
    work.get_data_mut()[ivfw..ivfw + nu].copy_from_slice(vfw_w.get_data());
    work.get_data_mut()[ivlw..ivlw + nu].copy_from_slice(vlw_w.get_data());
    iwork.get_data_mut()[idx..idx + nu].copy_from_slice(idx_w.get_data());
    iwork.get_data_mut()[idxp..idxp + nu].copy_from_slice(idxp_w.get_data());
    let k = out7.k;

    // Solve Secular Equation, compute DIFL, DIFR, and update VF, VL.
    let sigma_r = win(work.get_data(), isigma, nu);
    let w8len = (3 * k) as usize;
    let mut w8 = win(work.get_data(), iw, w8len);
    let info = (kit.lasd8)(
        icompq, k, d, z, vf, vl, difl, difr, ldgnum, &sigma_r, &mut w8,
    )?;
    work.get_data_mut()[iw..iw + w8len].copy_from_slice(w8.get_data());
    let result = Lasd6Out {
        k,
        givptr: out7.givptr,
        c: out7.c,
        s: out7.s,
        cs_set: out7.cs_set,
        info,
    };
    if info != 0 {
        return Ok(result);
    }

    // Save the poles if ICOMPQ = 1.
    if icompq == 1 {
        for i in 1..=k {
            let v: R = d[i];
            poles[(i, 1_i32)] = v;
            let s: R = work[i];
            poles[(i, 2_i32)] = s;
        }
    }

    // Unscale.
    if scalable {
        scale_range(d, 1, n, one, orgnrm, kit.safmin);
    }

    // Prepare the IDXQ sorting permutation.
    let n1 = k;
    let n2 = n - k;
    let mut idxq_w = win(idxq.get_data(), 0, nu);
    (kit.lamrg)(n1, n2, d, 1, -1, &mut idxq_w);
    idxq.get_data_mut()[..nu].copy_from_slice(idxq_w.get_data());
    Ok(result)
}
