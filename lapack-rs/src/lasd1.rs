//! Computes the SVD of an upper bidiagonal matrix obtained by merging two
//! smaller ones by appending a row.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd1` computes the SVD of an upper bidiagonal `n` by `m` matrix `B`
//! (`n = nl + nr + 1`, `m = n + sqre`) obtained by merging two smaller ones
//! by appending a row. The singular values and the singular vectors are
//! computed explicitly (see [`crate::lasd6`] for the factored variant). The
//! matrix is scaled by its largest entry, deflated by [`crate::lasd2`], the
//! secular equation is solved and the vectors are updated by
//! [`crate::lasd3`], and the singular values are scaled back and sorted.
//!
//! # Arguments
//! - `nl`, `nr`: The row dimensions of the upper and lower blocks, `>= 1`.
//! - `sqre`: `0` if the lower block is `nr` by `nr`; `1` if it is `nr` by
//!   `nr + 1`.
//! - `d`: The singular values of the two blocks on entry, the merged and
//!   sorted values on exit.
//! - `alpha`, `beta`: `[in/out]` - the diagonal and off-diagonal elements of
//!   the merging row; scaled in place by the largest entry, as in the
//!   reference.
//! - `u`, `ldu`: The left singular vectors of the two blocks (`n` by `n`);
//!   the merged ones on exit.
//! - `vt`, `ldvt`: The transposed right singular vectors (`m` by `m`).
//! - `idxq`: The sort order of each half on entry, of the merged set on exit.
//! - `iwork`: Integer workspace of dimension `4*n`.
//! - `work`: Real workspace of dimension `3*m**2 + 2*m`.
//!
//! # Returns
//! `Ok(0)`, or `Ok(info)` with `info > 0` if a singular value failed to
//! converge (a numerical outcome).
//!
//! # Errors
//! Validates `nl` (1), `nr` (2), `sqre` (3), `ldu` (8) and `ldvt` (10). The
//! last two are checked by [`crate::lasd2`] in the reference, which does not
//! pass its failure on.
//!
//! # Note
//! The reference hands sections of `work` and `iwork` to [`crate::lasd2`] and
//! [`crate::lasd3`]; each is copied out and back. `lasd2` writes four entries
//! of the type-count array, which overlap the following section of `iwork`
//! when `n < 4`; the copy-back order reproduces that.
//! This function is part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lamrg::{dlamrg, slamrg};
use crate::lascl::scale_range;
use crate::lasd2::{dlasd2, slasd2};
use crate::lasd3::{dlasd3, slasd3};

type Lasd2Fn<R> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    R,
    R,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
) -> Result<i32>;

type Lasd3Fn<R> = fn(
    i32,
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &FortranArray<i32>,
    &FortranArray<i32>,
    &mut FortranArray<R>,
) -> Result<i32>;

type Lamrg<R> = fn(i32, i32, &FortranArray<R>, i32, i32, &mut FortranArray<i32>);

struct Kit<R: RealScalar> {
    safmin: R,
    lasd2: Lasd2Fn<R>,
    lasd3: Lasd3Fn<R>,
    lamrg: Lamrg<R>,
}

macro_rules! lasd1_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $lasd2:ident, $lasd3:ident, $lamrg:ident) => {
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
            alpha: &mut $r,
            beta: &mut $r,
            u: &mut FortranArray<$r>,
            ldu: i32,
            vt: &mut FortranArray<$r>,
            ldvt: i32,
            idxq: &mut FortranArray<i32>,
            iwork: &mut FortranArray<i32>,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                lasd2: $lasd2,
                lasd3: $lasd3,
                lamrg: $lamrg,
            };
            lasd1(nl, nr, sqre, d, alpha, beta, u, ldu, vt, ldvt, idxq, iwork, work, &kit)
        }
    };
}

lasd1_wrapper!(
    /// Real Single Precision implementation of `lasd1`
    slasd1,
    f32,
    slamch,
    slasd2,
    slasd3,
    slamrg
);
lasd1_wrapper!(
    /// Real Double Precision implementation of `lasd1`
    dlasd1,
    f64,
    dlamch,
    dlasd2,
    dlasd3,
    dlamrg
);

/// Copy of `rows x cols` entries of `x` from 0-based `start` as a matrix.
fn win<T: Number>(x: &[T], start: usize, rows: usize, cols: usize) -> FortranArray<T> {
    FortranArray::new(&x[start..start + rows * cols], &[rows, cols])
}

/// Copy of `len` entries of `x` from 0-based `start` as a vector.
fn vwin<T: Number>(x: &[T], start: usize, len: usize) -> FortranArray<T> {
    FortranArray::new(&x[start..start + len], &[len])
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn lasd1<R: RealScalar>(
    nl: i32,
    nr: i32,
    sqre: i32,
    d: &mut FortranArray<R>,
    alpha: &mut R,
    beta: &mut R,
    u: &mut FortranArray<R>,
    ldu: i32,
    vt: &mut FortranArray<R>,
    ldvt: i32,
    idxq: &mut FortranArray<i32>,
    iwork: &mut FortranArray<i32>,
    work: &mut FortranArray<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    // Test the input parameters.
    if nl < 1 {
        return Err(LapackError::invalid_argument(1, "NL must be at least 1"));
    }
    if nr < 1 {
        return Err(LapackError::invalid_argument(2, "NR must be at least 1"));
    }
    if !(0..=1).contains(&sqre) {
        return Err(LapackError::invalid_argument(3, "SQRE must be 0 or 1"));
    }
    let n = nl + nr + 1;
    let m = n + sqre;
    if ldu < n {
        return Err(LapackError::invalid_argument(8, "LDU must be at least N"));
    }
    if ldvt < m {
        return Err(LapackError::invalid_argument(10, "LDVT must be at least M"));
    }

    let (zero, one) = (R::zero(), R::one());
    let (nu, mu) = (n as usize, m as usize);
    let (ldu2, ldvt2) = (n, m);

    // Book-keeping (0-based offsets into WORK and IWORK).
    let iz = 0;
    let isigma = iz + mu;
    let iu2 = isigma + nu;
    let ivt2 = iu2 + nu * nu;
    let iq = ivt2 + mu * mu;
    let idx = 0;
    let idxc = idx + nu;
    let coltyp = idxc + nu;
    let idxp = coltyp + nu;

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

    // Deflate singular values.
    let mut z_w = vwin(work.get_data(), iz, mu);
    let mut sigma_w = vwin(work.get_data(), isigma, nu);
    let mut u2_w = win(work.get_data(), iu2, nu, nu);
    let mut vt2_w = win(work.get_data(), ivt2, mu, mu);
    let mut idxp_w = vwin(iwork.get_data(), idxp, nu);
    let mut idx_w = vwin(iwork.get_data(), idx, nu);
    let mut idxc_w = vwin(iwork.get_data(), idxc, nu);
    let nct = nu.max(4);
    let mut coltyp_w = vwin(iwork.get_data(), coltyp, nct);
    let k = (kit.lasd2)(
        nl,
        nr,
        sqre,
        d,
        &mut z_w,
        *alpha,
        *beta,
        u,
        ldu,
        vt,
        ldvt,
        &mut sigma_w,
        &mut u2_w,
        ldu2,
        &mut vt2_w,
        ldvt2,
        &mut idxp_w,
        &mut idx_w,
        &mut idxc_w,
        idxq,
        &mut coltyp_w,
    )?;
    work.get_data_mut()[iz..iz + mu].copy_from_slice(z_w.get_data());
    work.get_data_mut()[isigma..isigma + nu].copy_from_slice(sigma_w.get_data());
    work.get_data_mut()[iu2..iu2 + nu * nu].copy_from_slice(u2_w.get_data());
    work.get_data_mut()[ivt2..ivt2 + mu * mu].copy_from_slice(vt2_w.get_data());
    iwork.get_data_mut()[idxp..idxp + nu].copy_from_slice(idxp_w.get_data());
    iwork.get_data_mut()[idx..idx + nu].copy_from_slice(idx_w.get_data());
    iwork.get_data_mut()[idxc..idxc + nu].copy_from_slice(idxc_w.get_data());
    iwork.get_data_mut()[coltyp..coltyp + nct].copy_from_slice(coltyp_w.get_data());

    // Solve secular equation and update singular vectors.
    let ldq = k;
    let ku = k as usize;
    let mut q_w = win(work.get_data(), iq, ku, ku);
    let idxc_r = vwin(iwork.get_data(), idxc, nu);
    let coltyp_r = vwin(iwork.get_data(), coltyp, nu);
    let info = (kit.lasd3)(
        nl, nr, sqre, k, d, &mut q_w, ldq, &sigma_w, u, ldu, &u2_w, ldu2, vt, ldvt, &mut vt2_w,
        ldvt2, &idxc_r, &coltyp_r, &mut z_w,
    )?;
    work.get_data_mut()[iq..iq + ku * ku].copy_from_slice(q_w.get_data());
    work.get_data_mut()[iz..iz + mu].copy_from_slice(z_w.get_data());
    work.get_data_mut()[ivt2..ivt2 + mu * mu].copy_from_slice(vt2_w.get_data());
    if info != 0 {
        return Ok(info);
    }

    // Unscale.
    if scalable {
        scale_range(d, 1, n, one, orgnrm, kit.safmin);
    }

    // Prepare the IDXQ sorting permutation.
    let n1 = k;
    let n2 = n - k;
    let mut idxq_w = vwin(idxq.get_data(), 0, nu);
    (kit.lamrg)(n1, n2, d, 1, -1, &mut idxq_w);
    idxq.get_data_mut()[..nu].copy_from_slice(idxq_w.get_data());
    Ok(0)
}
