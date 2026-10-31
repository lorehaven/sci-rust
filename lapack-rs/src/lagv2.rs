//! Computes the generalized Schur factorization of a real 2-by-2 matrix
//! pencil `(A, B)` where `B` is upper triangular.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lagv2` computes orthogonal (rotation) matrices `Q` (`csl`/`snl`) and
//! `Z` (`csr`/`snr`) such that `Q*(A,B)*Zᵀ` is in generalized Schur form:
//!
//! - If `(A, B)` has two real eigenvalues, `A` becomes upper triangular
//!   too.
//! - If `(A, B)` has a complex-conjugate eigenvalue pair, `B` becomes
//!   diagonal with `b11 >= b22 > 0` (and `A` stays full).
//!
//! Reuses three already-ported closed-form kernels: [`crate::lag2`] to
//! find the pencil's eigenvalues, [`crate::lartg`] to build each
//! zeroing rotation, and [`crate::lasv2`] for `B`'s SVD in the complex
//! case.
//!
//! # Arguments
//! - `a`: The 2-by-2 matrix `A` (mutable). On exit, the `A`-part of the
//!   generalized Schur form.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `b`: The 2-by-2 upper triangular matrix `B` (mutable). On exit, the
//!   `B`-part of the generalized Schur form.
//! - `ldb`: Leading dimension of `B`; same convention as `lda`.
//! - `alphar`, `alphai`, `beta`: On exit, length-2; the pencil's
//!   eigenvalues are `(alphar[k] + i*alphai[k]) / beta[k]`. `beta[k]` may
//!   be zero.
//! - `csl`, `snl`: On exit, the left rotation `Q`.
//! - `csr`, `snr`: On exit, the right rotation `Z`.
//!
//! # Note
//! Every `DROT` call in the reference rotates two rows or two columns of
//! `A`/`B` against each other - always within the *same* 2-by-2 array, so
//! (as with [`crate::getf2`]'s equivalent note) they're written out
//! directly here (`rot_rows`/`rot_cols`) rather than routed through the
//! public [`crate::blas::rot`], whose two-distinct-array signature can't
//! express an in-place self-rotation. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::lag2::{dlag2, slag2};
use crate::lartg::{dlartg, slartg};
use crate::lasv2::{dlasv2, slasv2};

/// Real Single Precision implementation of `lagv2`
#[allow(clippy::too_many_arguments)]
pub fn slagv2(
    a: &mut FortranArray<f32>,
    lda: i32,
    b: &mut FortranArray<f32>,
    ldb: i32,
    alphar: &mut FortranArray<f32>,
    alphai: &mut FortranArray<f32>,
    beta: &mut FortranArray<f32>,
    csl: &mut f32,
    snl: &mut f32,
    csr: &mut f32,
    snr: &mut f32,
) {
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    let ulp = crate::lamch::slamch(crate::lamch::MachineParam::Precision);
    lagv2(
        a, lda, b, ldb, alphar, alphai, beta, csl, snl, csr, snr, safmin, ulp, slag2, slartg,
        slasv2,
    );
}

/// Real Double Precision implementation of `lagv2`
#[allow(clippy::too_many_arguments)]
pub fn dlagv2(
    a: &mut FortranArray<f64>,
    lda: i32,
    b: &mut FortranArray<f64>,
    ldb: i32,
    alphar: &mut FortranArray<f64>,
    alphai: &mut FortranArray<f64>,
    beta: &mut FortranArray<f64>,
    csl: &mut f64,
    snl: &mut f64,
    csr: &mut f64,
    snr: &mut f64,
) {
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    let ulp = crate::lamch::dlamch(crate::lamch::MachineParam::Precision);
    lagv2(
        a, lda, b, ldb, alphar, alphai, beta, csl, snl, csr, snr, safmin, ulp, dlag2, dlartg,
        dlasv2,
    );
}

/// Rotates rows 1/2 of a 2-by-2 matrix: `row1 := cs*row1 + sn*row2`,
/// `row2 := cs*row2 - sn*row1` (evaluated from the original values), i.e.
/// the reference's `DROT(2, M(1,1), LDM, M(2,1), LDM, cs, sn)`.
fn rot_rows<T: Number>(m: &mut FortranArray<T>, cs: T, sn: T) {
    for j in 1..=2 {
        let x = m[(1_i32, j)];
        let y = m[(2_i32, j)];
        m[(1_i32, j)] = cs * x + sn * y;
        m[(2_i32, j)] = cs * y - sn * x;
    }
}

/// Rotates columns 1/2 of a 2-by-2 matrix, the column counterpart of
/// [`rot_rows`], i.e. the reference's `DROT(2, M(1,1), 1, M(1,2), 1, cs,
/// sn)`.
fn rot_cols<T: Number>(m: &mut FortranArray<T>, cs: T, sn: T) {
    for i in 1..=2 {
        let x = m[(i, 1_i32)];
        let y = m[(i, 2_i32)];
        m[(i, 1_i32)] = cs * x + sn * y;
        m[(i, 2_i32)] = cs * y - sn * x;
    }
}

type Lag2Fn<T> =
    fn(&FortranArray<T>, i32, &FortranArray<T>, i32, T, &mut T, &mut T, &mut T, &mut T, &mut T);
type LartgFn<T> = fn(T, T, &mut T, &mut T, &mut T);
type Lasv2Fn<T> = fn(T, T, T, &mut T, &mut T, &mut T, &mut T, &mut T, &mut T);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
fn lagv2<T: Number + num_core::traits::Float>(
    a: &mut FortranArray<T>,
    _lda: i32,
    b: &mut FortranArray<T>,
    _ldb: i32,
    alphar: &mut FortranArray<T>,
    alphai: &mut FortranArray<T>,
    beta: &mut FortranArray<T>,
    csl: &mut T,
    snl: &mut T,
    csr: &mut T,
    snr: &mut T,
    safmin: T,
    ulp: T,
    lag2: Lag2Fn<T>,
    lartg: LartgFn<T>,
    lasv2: Lasv2Fn<T>,
) {
    let zero = T::zero();
    let one = T::one();
    let mut ignore = zero;

    // Scale A.
    let anorm = (a[(1_i32, 1_i32)].abs() + a[(2_i32, 1_i32)].abs())
        .max(a[(1_i32, 2_i32)].abs() + a[(2_i32, 2_i32)].abs())
        .max(safmin);
    let ascale = one / anorm;
    a[(1_i32, 1_i32)] *= ascale;
    a[(1_i32, 2_i32)] *= ascale;
    a[(2_i32, 1_i32)] *= ascale;
    a[(2_i32, 2_i32)] *= ascale;

    // Scale B.
    let bnorm = b[(1_i32, 1_i32)]
        .abs()
        .max(b[(1_i32, 2_i32)].abs() + b[(2_i32, 2_i32)].abs())
        .max(safmin);
    let bscale = one / bnorm;
    b[(1_i32, 1_i32)] *= bscale;
    b[(1_i32, 2_i32)] *= bscale;
    b[(2_i32, 2_i32)] *= bscale;

    let wi;
    let mut wr1 = zero;
    let mut scale1 = one;

    if a[(2_i32, 1_i32)].abs() <= ulp {
        // A can be deflated.
        *csl = one;
        *snl = zero;
        *csr = one;
        *snr = zero;
        a[(2_i32, 1_i32)] = zero;
        b[(2_i32, 1_i32)] = zero;
        wi = zero;
    } else if b[(1_i32, 1_i32)].abs() <= ulp {
        // B is singular at (1,1).
        lartg(a[(1_i32, 1_i32)], a[(2_i32, 1_i32)], csl, snl, &mut ignore);
        *csr = one;
        *snr = zero;
        rot_rows(a, *csl, *snl);
        rot_rows(b, *csl, *snl);
        a[(2_i32, 1_i32)] = zero;
        b[(1_i32, 1_i32)] = zero;
        b[(2_i32, 1_i32)] = zero;
        wi = zero;
    } else if b[(2_i32, 2_i32)].abs() <= ulp {
        // B is singular at (2,2).
        lartg(a[(2_i32, 2_i32)], a[(2_i32, 1_i32)], csr, snr, &mut ignore);
        *snr = -*snr;
        rot_cols(a, *csr, *snr);
        rot_cols(b, *csr, *snr);
        *csl = one;
        *snl = zero;
        a[(2_i32, 1_i32)] = zero;
        b[(2_i32, 1_i32)] = zero;
        b[(2_i32, 2_i32)] = zero;
        wi = zero;
    } else {
        // B is nonsingular: compute the eigenvalues of (A, B).
        let (mut scale2, mut wr2, mut wi_out) = (zero, zero, zero);
        lag2(
            a,
            2,
            b,
            2,
            safmin,
            &mut scale1,
            &mut scale2,
            &mut wr1,
            &mut wr2,
            &mut wi_out,
        );
        wi = wi_out;

        if wi == zero {
            // Two real eigenvalues: compute s*A - w*B.
            let h1 = scale1 * a[(1_i32, 1_i32)] - wr1 * b[(1_i32, 1_i32)];
            let h2 = scale1 * a[(1_i32, 2_i32)] - wr1 * b[(1_i32, 2_i32)];
            let h3 = scale1 * a[(2_i32, 2_i32)] - wr1 * b[(2_i32, 2_i32)];

            let rr = crate::lapy2::lapy2(h1, h2);
            let qq = crate::lapy2::lapy2(scale1 * a[(2_i32, 1_i32)], h3);

            if rr > qq {
                // Zero the (1,1) element of (sA - wB).
                lartg(h2, h1, csr, snr, &mut ignore);
            } else {
                // Zero the (2,1) element of (sA - wB).
                lartg(h3, scale1 * a[(2_i32, 1_i32)], csr, snr, &mut ignore);
            }
            *snr = -*snr;
            rot_cols(a, *csr, *snr);
            rot_cols(b, *csr, *snr);

            // Infinity norms of A and B.
            let h1n = (a[(1_i32, 1_i32)].abs() + a[(1_i32, 2_i32)].abs())
                .max(a[(2_i32, 1_i32)].abs() + a[(2_i32, 2_i32)].abs());
            let h2n = (b[(1_i32, 1_i32)].abs() + b[(1_i32, 2_i32)].abs())
                .max(b[(2_i32, 1_i32)].abs() + b[(2_i32, 2_i32)].abs());

            if (scale1 * h1n) >= wr1.abs() * h2n {
                // Zero out B(2,1).
                lartg(b[(1_i32, 1_i32)], b[(2_i32, 1_i32)], csl, snl, &mut ignore);
            } else {
                // Zero out A(2,1).
                lartg(a[(1_i32, 1_i32)], a[(2_i32, 1_i32)], csl, snl, &mut ignore);
            }
            rot_rows(a, *csl, *snl);
            rot_rows(b, *csl, *snl);

            a[(2_i32, 1_i32)] = zero;
            b[(2_i32, 1_i32)] = zero;
        } else {
            // Complex conjugate eigenvalue pair: SVD of B.
            let (mut ssmin, mut ssmax) = (zero, zero);
            lasv2(
                b[(1_i32, 1_i32)],
                b[(1_i32, 2_i32)],
                b[(2_i32, 2_i32)],
                &mut ssmin,
                &mut ssmax,
                snr,
                csr,
                snl,
                csl,
            );

            // (A, B) := Q*(A, B)*Zᵀ.
            rot_rows(a, *csl, *snl);
            rot_rows(b, *csl, *snl);
            rot_cols(a, *csr, *snr);
            rot_cols(b, *csr, *snr);

            b[(2_i32, 1_i32)] = zero;
            b[(1_i32, 2_i32)] = zero;
        }
    }

    // Unscaling.
    a[(1_i32, 1_i32)] = anorm * a[(1_i32, 1_i32)];
    a[(2_i32, 1_i32)] = anorm * a[(2_i32, 1_i32)];
    a[(1_i32, 2_i32)] = anorm * a[(1_i32, 2_i32)];
    a[(2_i32, 2_i32)] = anorm * a[(2_i32, 2_i32)];
    b[(1_i32, 1_i32)] = bnorm * b[(1_i32, 1_i32)];
    b[(2_i32, 1_i32)] = bnorm * b[(2_i32, 1_i32)];
    b[(1_i32, 2_i32)] = bnorm * b[(1_i32, 2_i32)];
    b[(2_i32, 2_i32)] = bnorm * b[(2_i32, 2_i32)];

    if wi == zero {
        alphar[1_i32] = a[(1_i32, 1_i32)];
        alphar[2_i32] = a[(2_i32, 2_i32)];
        alphai[1_i32] = zero;
        alphai[2_i32] = zero;
        beta[1_i32] = b[(1_i32, 1_i32)];
        beta[2_i32] = b[(2_i32, 2_i32)];
    } else {
        alphar[1_i32] = anorm * wr1 / scale1 / bnorm;
        alphai[1_i32] = anorm * wi / scale1 / bnorm;
        alphar[2_i32] = alphar[1_i32];
        alphai[2_i32] = -alphai[1_i32];
        beta[1_i32] = one;
        beta[2_i32] = one;
    }
}
