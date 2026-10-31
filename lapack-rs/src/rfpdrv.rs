//! Cholesky and triangular solves in RFP format: `pftrf`, `pftri`, `pftrs`, `tftri`, `tfsm`, `sfrk`, `hfrk`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pftrf` computes the Cholesky factorization of a symmetric (Hermitian)
//! positive definite matrix held in rectangular full packed (RFP) format,
//! `pftri` its inverse from the factor and `pftrs` solves with the factor.
//! `tftri` inverts a triangular RFP matrix and `tfsm` solves a triangular
//! system with one. `sfrk` (`hfrk`) performs a rank-k update of a symmetric
//! (Hermitian) RFP matrix.
//!
//! # Arguments
//! - `transr`: [`Trans::NoTranspose`] for the normal RFP array, otherwise
//!   the transposed one ([`Trans::Transpose`] real,
//!   [`Trans::ConjugateTranspose`] complex).
//! - `uplo`, `n`, `a`: The matrix in RFP format, `n(n+1)/2` entries.
//! - `nrhs`, `b`, `ldb` (`pftrs`, `tfsm`): The right hand sides.
//!
//! # Errors
//! The option and dimension arguments at the reference positions.
//!
//! # Returns
//! `Ok(info)`: positive when the matrix is not positive definite (`pftrf`) or
//! a diagonal element is zero (`pftri`, `tftri`).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::herk::herk;
use crate::blas::syrk::syrk;
use crate::blas::trmm::trmm;
use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::helpers::rfpwin::{Kit, lauum_w, ldw, potrf_w, trtri_w, win, wput};
use crate::options::{Diag, Side, Trans, Uplo};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};

/// `-x` for real and complex.
fn neg<T: Scalar + Number>(x: T) -> T {
    x.scale_real(-<T::Real as num_core::One>::one())
}

fn check_transr(cx: bool, transr: Trans) -> Result<bool> {
    match (cx, transr) {
        (_, Trans::NoTranspose) | (false, Trans::Transpose) | (true, Trans::ConjugateTranspose) => {
            Ok(transr == Trans::NoTranspose)
        }
        _ => Err(LapackError::invalid_argument(
            1,
            "TRANSR must be N or T (C for complex)",
        )),
    }
}

macro_rules! rfp_driver {
    ($(#[$doc:meta])* $pftrf:ident, $pftri:ident, $pftrs:ident, $tftri:ident, $tfsm:ident, $t:ty,
     $cx:expr, $potrf:ident, $trtri:literal, $lauum:literal, $f_pftrf:ident, $f_pftri:ident, $f_pftrs:ident,
     $f_tftri:ident, $f_tfsm:ident $(, $r:ty)?) => {
        fn kit() -> Kit<$t> {
            Kit { potrf: $potrf, trtri_name: $trtri, lauum_name: $lauum, complex: $cx }
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $pftrf(transr: Trans, uplo: Uplo, n: i32, a: &mut FortranArray<$t>) -> Result<i32> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if n == 0 {
                return Ok(0);
            }
            $f_pftrf $(::<$t, $r>)? (&kit(), normal, uplo == Uplo::Lower, n, a.get_data_mut())
        }

        /// RFP inverse from the Cholesky factor.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $pftri(transr: Trans, uplo: Uplo, n: i32, a: &mut FortranArray<$t>) -> Result<i32> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if n == 0 {
                return Ok(0);
            }
            $f_pftri $(::<$t, $r>)? (&kit(), normal, uplo == Uplo::Lower, n, a.get_data_mut())
        }

        /// Solves with the RFP Cholesky factor.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $pftrs(
            transr: Trans, uplo: Uplo, n: i32, nrhs: i32, a: &FortranArray<$t>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(4, "NRHS must be non-negative"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(7, "LDB must be at least max(1, N)"));
            } else if n == 0 || nrhs == 0 {
                return Ok(0);
            }
            $f_pftrs $(::<$t, $r>)? (&kit(), normal, uplo, n, nrhs, a.get_data(), b.get_data_mut(), ldb)
        }

        /// Inverse of a triangular RFP matrix.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tftri(transr: Trans, uplo: Uplo, diag: Diag, n: i32, a: &mut FortranArray<$t>) -> Result<i32> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(4, "N must be non-negative"));
            } else if n == 0 {
                return Ok(0);
            }
            $f_tftri $(::<$t, $r>)? (&kit(), normal, uplo == Uplo::Lower, diag, n, a.get_data_mut())
        }

        /// Solves a triangular system with an RFP matrix.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tfsm(
            transr: Trans, side: Side, uplo: Uplo, trans: Trans, diag: Diag, m: i32, n: i32, alpha: $t,
            a: &FortranArray<$t>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<()> {
            let normal = check_transr($cx, transr)?;
            let trans_ok = trans == Trans::NoTranspose || trans == (if $cx { Trans::ConjugateTranspose } else { Trans::Transpose });
            if !trans_ok {
                return Err(LapackError::invalid_argument(4, "TRANS must be N or T (C for complex)"));
            } else if m < 0 {
                return Err(LapackError::invalid_argument(6, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(7, "N must be non-negative"));
            } else if ldb < 1.max(m) {
                return Err(LapackError::invalid_argument(11, "LDB must be at least max(1, M)"));
            }
            if m == 0 || n == 0 {
                return Ok(());
            }
            let zero = <$t as num_core::Zero>::zero();
            let ldbu = ldb as usize;
            if alpha == zero {
                let bd = b.get_data_mut();
                for j in 0..n as usize {
                    for i in 0..m as usize {
                        bd[i + j * ldbu] = zero;
                    }
                }
                return Ok(());
            }
            $f_tfsm $(::<$t, $r>)? (
                &kit(), normal, side == Side::Left, uplo == Uplo::Lower, trans == Trans::NoTranspose, diag, m, n, alpha,
                a.get_data(), b.get_data_mut(), ldb,
            )
            .map(|_| ())
        }
    };
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn pftrf_real<T: Scalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lower: bool,
    n: i32,
    a: &mut [T],
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let (mut k, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    if ((n % 2) == 0) {
        k = (n / 2);
        nisodd = false;
    } else {
        nisodd = true;
    }
    if lower {
        n2 = (n / 2);
        n1 = (n - n2);
    } else {
        n1 = (n / 2);
        n2 = (n - n1);
    }
    if nisodd {
        if normaltransr {
            if lower {
                info = potrf_w(kit, a, Uplo::Lower, n1, 0, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n, n1, n1);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trsm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::Transpose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        one,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
                {
                    let aw_ = win(a, n1, n, n2, n1);
                    let mut cw_ = win(a, n, n, n2, n2);
                    syrk(
                        true,
                        true,
                        n2,
                        n1,
                        neg(one),
                        &aw_,
                        ldw(n2),
                        one,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, n, n, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, n2, n, n);
                if (info > 0) {
                    info = (info + n1);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Lower, n1, n2, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n2, n, n1, n1);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trsm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
                {
                    let aw_ = win(a, 0, n, n1, n2);
                    let mut cw_ = win(a, n1, n, n2, n2);
                    syrk(
                        false,
                        true,
                        n2,
                        n1,
                        neg(one),
                        &aw_,
                        ldw(n1),
                        one,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, n2, n1, n);
                if (info > 0) {
                    info = (info + n1);
                }
            }
        } else {
            if lower {
                info = potrf_w(kit, a, Uplo::Upper, n1, 0, n1);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n1, n1, n1);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trsm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::Transpose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
                {
                    let aw_ = win(a, (n1 * n1), n1, n1, n2);
                    let mut cw_ = win(a, 1, n1, n2, n2);
                    syrk(
                        false,
                        false,
                        n2,
                        n1,
                        neg(one),
                        &aw_,
                        ldw(n1),
                        one,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, 1, n1, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, n2, 1, n1);
                if (info > 0) {
                    info = (info + n1);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Upper, n1, (n2 * n2), n2);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (n2 * n2), n2, n1, n1);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trsm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        one,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
                {
                    let aw_ = win(a, 0, n2, n2, n1);
                    let mut cw_ = win(a, (n1 * n2), n2, n2, n2);
                    syrk(
                        true,
                        false,
                        n2,
                        n1,
                        neg(one),
                        &aw_,
                        ldw(n2),
                        one,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, (n1 * n2), n2, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, n2, (n1 * n2), n2);
                if (info > 0) {
                    info = (info + n1);
                }
            }
        }
    } else {
        if normaltransr {
            if lower {
                info = potrf_w(kit, a, Uplo::Lower, k, 1, (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 1, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trsm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::Transpose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut cw_ = win(a, 0, (n + 1), k, k);
                    syrk(
                        true,
                        true,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        one,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, k, 0, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Lower, k, (k + 1), (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trsm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut cw_ = win(a, k, (n + 1), k, k);
                    syrk(
                        false,
                        true,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        one,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, k, (n + 1), k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, k, k, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
            }
        } else {
            if lower {
                info = potrf_w(kit, a, Uplo::Upper, k, (k), k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, k, n1, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trsm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::Transpose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut cw_ = win(a, 0, k, k, k);
                    syrk(
                        false,
                        false,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        one,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, k, 0, k);
                if (info > 0) {
                    info = (info + k);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Upper, k, (k * (k + 1)), k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trsm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut cw_ = win(a, (k * k), k, k, k);
                    syrk(
                        true,
                        false,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        one,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, (k * k), k, k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, k, (k * k), k);
                if (info > 0) {
                    info = (info + k);
                }
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn tftri_real<T: Scalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lower: bool,
    diag: Diag,
    n: i32,
    a: &mut [T],
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let (mut k, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    if ((n % 2) == 0) {
        k = (n / 2);
        nisodd = false;
    } else {
        nisodd = true;
    }
    if lower {
        n2 = (n / 2);
        n1 = (n - n2);
    } else {
        n1 = (n / 2);
        n2 = (n - n1);
    }
    if nisodd {
        if normaltransr {
            if lower {
                info = trtri_w(kit, a, Uplo::Lower, diag, n1, 0, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n, n1, n1);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        n2,
                        n1,
                        neg(one),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, n2, n, n);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n, n, n2, n2);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::Transpose,
                        diag,
                        n2,
                        n1,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Lower, diag, n1, n2, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n2, n, n1, n1);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::Transpose,
                        diag,
                        n1,
                        n2,
                        neg(one),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, n2, n1, n);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n1, n, n2, n2);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
            }
        } else {
            if lower {
                info = trtri_w(kit, a, Uplo::Upper, diag, n1, 0, n1);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n1, n1, n1);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        n1,
                        n2,
                        neg(one),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, n2, 1, n1);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 1, n1, n2, n2);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::Transpose,
                        diag,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Upper, diag, n1, (n2 * n2), n2);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (n2 * n2), n2, n1, n1);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::Transpose,
                        diag,
                        n2,
                        n1,
                        neg(one),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, n2, (n1 * n2), n2);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (n1 * n2), n2, n2, n2);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        n2,
                        n1,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
            }
        }
    } else {
        if normaltransr {
            if lower {
                info = trtri_w(kit, a, Uplo::Lower, diag, k, 1, (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 1, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, k, 0, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::Transpose,
                        diag,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Lower, diag, k, (k + 1), (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::Transpose,
                        diag,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, k, k, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, k, (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
            }
        } else {
            if lower {
                info = trtri_w(kit, a, Uplo::Upper, diag, k, k, k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, k, k, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, k, 0, k);
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::Transpose,
                        diag,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Upper, diag, k, (k * (k + 1)), k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::Transpose,
                        diag,
                        k,
                        k,
                        neg(one),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, k, (k * k), k);
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k * k), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn pftri_real<T: Scalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lower: bool,
    n: i32,
    a: &mut [T],
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let (mut k, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    info = tftri_real(kit, normaltransr, uplo == Uplo::Lower, Diag::NonUnit, n, a)?;
    if (info > 0) {
        return Ok(info);
    }
    if ((n % 2) == 0) {
        k = (n / 2);
        nisodd = false;
    } else {
        nisodd = true;
    }
    if lower {
        n2 = (n / 2);
        n1 = (n - n2);
    } else {
        n1 = (n / 2);
        n2 = (n - n1);
    }
    if nisodd {
        if normaltransr {
            if lower {
                lauum_w(kit, a, Uplo::Lower, n1, 0, n);
                info = 0;
                {
                    let aw_ = win(a, n1, n, n2, n1);
                    let mut cw_ = win(a, 0, n, n1, n1);
                    syrk(
                        false,
                        false,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n2),
                        one,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, n, n, n2, n2);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, n2, n, n);
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Lower, n1, n2, n);
                info = 0;
                {
                    let aw_ = win(a, 0, n, n1, n2);
                    let mut cw_ = win(a, n2, n, n1, n1);
                    syrk(
                        true,
                        false,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n1),
                        one,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, n2, n, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, n1, n, n2, n2);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::Transpose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, n2, n1, n);
                info = 0;
            }
        } else {
            if lower {
                lauum_w(kit, a, Uplo::Upper, n1, 0, n1);
                info = 0;
                {
                    let aw_ = win(a, (n1 * n1), n1, n1, n2);
                    let mut cw_ = win(a, 0, n1, n1, n1);
                    syrk(
                        true,
                        true,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n1),
                        one,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n1, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, 1, n1, n2, n2);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, n2, 1, n1);
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Upper, n1, (n2 * n2), n2);
                info = 0;
                {
                    let aw_ = win(a, 0, n2, n2, n1);
                    let mut cw_ = win(a, (n2 * n2), n2, n1, n1);
                    syrk(
                        false,
                        true,
                        n1,
                        n2,
                        one,
                        &aw_,
                        ldw(n2),
                        one,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, (n2 * n2), n2, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, (n1 * n2), n2, n2, n2);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::Transpose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        one,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, n2, (n1 * n2), n2);
                info = 0;
            }
        }
    } else {
        if normaltransr {
            if lower {
                lauum_w(kit, a, Uplo::Lower, k, 1, (n + 1));
                info = 0;
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut cw_ = win(a, 1, (n + 1), k, k);
                    syrk(false, false, k, k, one, &aw_, ldw(k), one, &mut cw_, ldw(k))?;
                    wput(a, 1, (n + 1), k, k, &cw_);
                }
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, k, 0, (n + 1));
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Lower, k, (k + 1), (n + 1));
                info = 0;
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut cw_ = win(a, (k + 1), (n + 1), k, k);
                    syrk(true, false, k, k, one, &aw_, ldw(k), one, &mut cw_, ldw(k))?;
                    wput(a, (k + 1), (n + 1), k, k, &cw_);
                }
                {
                    let aw_ = win(a, k, (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::Transpose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, k, k, (n + 1));
                info = 0;
            }
        } else {
            if lower {
                lauum_w(kit, a, Uplo::Upper, k, k, k);
                info = 0;
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut cw_ = win(a, k, k, k, k);
                    syrk(true, true, k, k, one, &aw_, ldw(k), one, &mut cw_, ldw(k))?;
                    wput(a, k, k, k, k, &cw_);
                }
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, k, 0, k);
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Upper, k, (k * (k + 1)), k);
                info = 0;
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut cw_ = win(a, (k * (k + 1)), k, k, k);
                    syrk(false, true, k, k, one, &aw_, ldw(k), one, &mut cw_, ldw(k))?;
                    wput(a, (k * (k + 1)), k, k, k, &cw_);
                }
                {
                    let aw_ = win(a, (k * k), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::Transpose,
                        Diag::NonUnit,
                        k,
                        k,
                        one,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, k, (k * k), k);
                info = 0;
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn pftrs_real<T: Scalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &[T],
    b: &mut [T],
    ldb: i32,
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let mut info = (0i32);
    let lower = uplo == Uplo::Lower;
    if lower {
        tfsm_real(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            true,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            b,
            ldb,
        )?;
        tfsm_real(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            false,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            b,
            ldb,
        )?;
    } else {
        tfsm_real(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            false,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            b,
            ldb,
        )?;
        tfsm_real(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            true,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            b,
            ldb,
        )?;
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn tfsm_real<T: Scalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lside: bool,
    lower: bool,
    notrans: bool,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: T,
    a: &[T],
    b: &mut [T],
    ldb: i32,
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let (mut m1, mut m2, mut n1, mut n2, mut k, mut i, mut j, mut misodd, mut nisodd, mut info) =
        (0i32, 0i32, 0i32, 0i32, 0i32, 0i32, 0i32, false, false, 0i32);
    if lside {
        if ((m % 2) == 0) {
            misodd = false;
            k = (m / 2);
        } else {
            misodd = true;
            if lower {
                m2 = (m / 2);
                m1 = (m - m2);
            } else {
                m1 = (m / 2);
                m2 = (m - m1);
            }
        }
        if misodd {
            if normaltransr {
                if lower {
                    if notrans {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                            {
                                let aw_ = win(a, m1, m, m2, m1);
                                let bw_ = win(b, 0, ldb, m1, n);
                                let mut cw_ = win(b, m1, ldb, m2, n);
                                gemm(
                                    Trans::NoTranspose,
                                    Trans::NoTranspose,
                                    m2,
                                    n,
                                    m1,
                                    neg(one),
                                    &aw_,
                                    ldw(m2),
                                    &bw_,
                                    ldw(m1),
                                    alpha,
                                    &mut cw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &cw_);
                            }
                            {
                                let aw_ = win(a, m, m, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::Transpose,
                                    diag,
                                    m2,
                                    n,
                                    one,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                        }
                    } else {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::Transpose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, m, m, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::NoTranspose,
                                    diag,
                                    m2,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                            {
                                let aw_ = win(a, m1, m, m2, m1);
                                let bw_ = win(b, m1, ldb, m2, n);
                                let mut cw_ = win(b, 0, ldb, m1, n);
                                gemm(
                                    Trans::Transpose,
                                    Trans::NoTranspose,
                                    m1,
                                    n,
                                    m2,
                                    neg(one),
                                    &aw_,
                                    ldw(m2),
                                    &bw_,
                                    ldw(m2),
                                    alpha,
                                    &mut cw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &cw_);
                            }
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::Transpose,
                                    diag,
                                    m1,
                                    n,
                                    one,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, m2, m, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m1,
                                n,
                                alpha,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m, m1, m2);
                            let bw_ = win(b, 0, ldb, m1, n);
                            let mut cw_ = win(b, m1, ldb, m2, n);
                            gemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                m2,
                                n,
                                m1,
                                neg(one),
                                &aw_,
                                ldw(m1),
                                &bw_,
                                ldw(m1),
                                alpha,
                                &mut cw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &cw_);
                        }
                        {
                            let aw_ = win(a, m1, m, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m2,
                                n,
                                one,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, m1, m, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m2,
                                n,
                                alpha,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m, m1, m2);
                            let bw_ = win(b, m1, ldb, m2, n);
                            let mut cw_ = win(b, 0, ldb, m1, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m1,
                                n,
                                m2,
                                neg(one),
                                &aw_,
                                ldw(m1),
                                &bw_,
                                ldw(m2),
                                alpha,
                                &mut cw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &cw_);
                        }
                        {
                            let aw_ = win(a, m2, m, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m1,
                                n,
                                one,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::Transpose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::Transpose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                            {
                                let aw_ = win(a, (m1 * m1), m1, m1, m2);
                                let bw_ = win(b, 0, ldb, m1, n);
                                let mut cw_ = win(b, m1, ldb, m2, n);
                                gemm(
                                    Trans::Transpose,
                                    Trans::NoTranspose,
                                    m2,
                                    n,
                                    m1,
                                    neg(one),
                                    &aw_,
                                    ldw(m1),
                                    &bw_,
                                    ldw(m1),
                                    alpha,
                                    &mut cw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &cw_);
                            }
                            {
                                let aw_ = win(a, 1, m1, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::NoTranspose,
                                    diag,
                                    m2,
                                    n,
                                    one,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                        }
                    } else {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, 1, m1, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::Transpose,
                                    diag,
                                    m2,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                            {
                                let aw_ = win(a, (m1 * m1), m1, m1, m2);
                                let bw_ = win(b, m1, ldb, m2, n);
                                let mut cw_ = win(b, 0, ldb, m1, n);
                                gemm(
                                    Trans::NoTranspose,
                                    Trans::NoTranspose,
                                    m1,
                                    n,
                                    m2,
                                    neg(one),
                                    &aw_,
                                    ldw(m1),
                                    &bw_,
                                    ldw(m2),
                                    alpha,
                                    &mut cw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &cw_);
                            }
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    one,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, (m2 * m2), m2, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m1,
                                n,
                                alpha,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m2, m2, m1);
                            let bw_ = win(b, 0, ldb, m1, n);
                            let mut cw_ = win(b, m1, ldb, m2, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m2,
                                n,
                                m1,
                                neg(one),
                                &aw_,
                                ldw(m2),
                                &bw_,
                                ldw(m1),
                                alpha,
                                &mut cw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (m1 * m2), m2, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m2,
                                n,
                                one,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (m1 * m2), m2, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m2,
                                n,
                                alpha,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m2, m2, m1);
                            let bw_ = win(b, m1, ldb, m2, n);
                            let mut cw_ = win(b, 0, ldb, m1, n);
                            gemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                m1,
                                n,
                                m2,
                                neg(one),
                                &aw_,
                                ldw(m2),
                                &bw_,
                                ldw(m2),
                                alpha,
                                &mut cw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (m2 * m2), m2, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m1,
                                n,
                                one,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                    }
                }
            }
        } else {
            if normaltransr {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 1, (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, 1, (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, k, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, k, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(one),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                }
            }
        }
    } else {
        if ((n % 2) == 0) {
            nisodd = false;
            k = (n / 2);
        } else {
            nisodd = true;
            if lower {
                n2 = (n / 2);
                n1 = (n - n2);
            } else {
                n1 = (n / 2);
                n2 = (n - n1);
            }
        }
        if nisodd {
            if normaltransr {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, n, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, n1, n, n2, n1);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n1,
                                n2,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                one,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, n1, n, n2, n1);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                n2,
                                n1,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, n, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                one,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, n2, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, 0, n, n1, n2);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n2,
                                n1,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, n1, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                one,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, n1, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, 0, n, n1, n2);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                n1,
                                n2,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, n2, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                one,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 1, n1, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, (n1 * n1), n1, n1, n2);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                n1,
                                n2,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, n1, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                n1,
                                one,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, n1, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, (n1 * n1), n1, n1, n2);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n2,
                                n1,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, 1, n1, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                n2,
                                one,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, (n2 * n2), n2, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, 0, n2, n2, n1);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                n2,
                                n1,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, (n1 * n2), n2, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                n2,
                                one,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (n1 * n2), n2, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, 0, n2, n2, n1);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n1,
                                n2,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, (n2 * n2), n2, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                n1,
                                one,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    }
                }
            }
        } else {
            if normaltransr {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 0, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, 1, (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 1, (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, 0, (n + 1), k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, k, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, k, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, 0, (n + 1), k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, 0, k, k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::Transpose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, 0, k, k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(one),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::Transpose,
                                diag,
                                m,
                                k,
                                one,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    }
                }
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn sfrk_real<T: Scalar + Number>(
    normaltransr: bool,
    lower: bool,
    notrans: bool,
    n: i32,
    k: i32,
    alpha: T,
    a: &[T],
    lda: i32,
    beta: T,
    c: &mut [T],
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let (mut nk, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    if ((n % 2) == 0) {
        nisodd = false;
        nk = (n / 2);
    } else {
        nisodd = true;
        if lower {
            n2 = (n / 2);
            n1 = (n - n2);
        } else {
            n1 = (n / 2);
            n2 = (n - n1);
        }
    }
    if nisodd {
        if normaltransr {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, 0, n, n1, n1);
                        syrk(
                            true,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, ((n + 1) - 1), n, n2, n2);
                        syrk(
                            true,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let bw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n1);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            n2,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            &bw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n1, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, 0, n, n1, n1);
                        syrk(
                            false,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, ((n + 1) - 1), n, n2, n2);
                        syrk(
                            false,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let bw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n1);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            n2,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n1, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, ((n2 + 1) - 1), n, n1, n1);
                        syrk(
                            true,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, ((n2 + 1) - 1), n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (n2 - 1), lda, n2, k);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n2);
                        syrk(
                            true,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let bw_ = win(a, (n2 - 1), lda, n2, k);
                        let mut cw_ = win(c, 0, n, n1, n2);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            n1,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            &bw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n2, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, ((n2 + 1) - 1), n, n1, n1);
                        syrk(
                            false,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, ((n2 + 1) - 1), n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n2 - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n2);
                        syrk(
                            false,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let bw_ = win(a, ((n2 - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, 0, n, n1, n2);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            n1,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n2, &cw_);
                    }
                }
            }
        } else {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, 0, n1, n1, n1);
                        syrk(
                            true,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n1, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, (2 - 1), n1, n2, n2);
                        syrk(
                            true,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (2 - 1), n1, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let bw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, (((n1 * n1) + 1) - 1), n1, n1, n2);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            n1,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            &bw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n1 * n1) + 1) - 1), n1, n1, n2, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, 0, n1, n1, n1);
                        syrk(
                            false,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n1, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, (2 - 1), n1, n2, n2);
                        syrk(
                            false,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (2 - 1), n1, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let bw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, (((n1 * n1) + 1) - 1), n1, n1, n2);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            n1,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n1 * n1) + 1) - 1), n1, n1, n2, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, (((n2 * n2) + 1) - 1), n2, n1, n1);
                        syrk(
                            true,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n2 * n2) + 1) - 1), n2, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, (((n1 * n2) + 1) - 1), n2, n2, n2);
                        syrk(
                            true,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (((n1 * n2) + 1) - 1), n2, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let bw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, 0, n2, n2, n1);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            n2,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            &bw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, 0, n2, n2, n1, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, (((n2 * n2) + 1) - 1), n2, n1, n1);
                        syrk(
                            false,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n2 * n2) + 1) - 1), n2, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, (((n1 * n2) + 1) - 1), n2, n2, n2);
                        syrk(
                            false,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (((n1 * n2) + 1) - 1), n2, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let bw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, 0, n2, n2, n1);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            n2,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, 0, n2, n2, n1, &cw_);
                    }
                }
            }
        }
    } else {
        if normaltransr {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, (2 - 1), (n + 1), nk, nk);
                        syrk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (2 - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        syrk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let bw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, (2 - 1), (n + 1), nk, nk);
                        syrk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (2 - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        syrk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let bw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        syrk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, ((nk + 1) - 1), (n + 1), nk, nk);
                        syrk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let bw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        syrk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, ((nk + 1) - 1), (n + 1), nk, nk);
                        syrk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let bw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                }
            }
        } else {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, ((nk + 1) - 1), nk, nk, nk);
                        syrk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        syrk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let bw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, ((nk + 1) - 1), nk, nk, nk);
                        syrk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        syrk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let bw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk);
                        syrk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, (((nk * nk) + 1) - 1), nk, nk, nk);
                        syrk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let bw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk);
                        syrk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, (((nk * nk) + 1) - 1), nk, nk, nk);
                        syrk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let bw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        gemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                }
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn pftrf_cplx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lower: bool,
    n: i32,
    a: &mut [T],
) -> Result<i32> {
    let (zero_r, one_r) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let (mut k, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    if ((n % 2) == 0) {
        k = (n / 2);
        nisodd = false;
    } else {
        nisodd = true;
    }
    if lower {
        n2 = (n / 2);
        n1 = (n - n2);
    } else {
        n1 = (n / 2);
        n2 = (n - n1);
    }
    if nisodd {
        if normaltransr {
            if lower {
                info = potrf_w(kit, a, Uplo::Lower, n1, 0, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n, n1, n1);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trsm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        cone,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
                {
                    let aw_ = win(a, n1, n, n2, n1);
                    let mut cw_ = win(a, n, n, n2, n2);
                    herk(
                        true,
                        true,
                        n2,
                        n1,
                        -(one_r),
                        &aw_,
                        ldw(n2),
                        one_r,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, n, n, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, n2, n, n);
                if (info > 0) {
                    info = (info + n1);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Lower, n1, n2, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n2, n, n1, n1);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trsm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        cone,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
                {
                    let aw_ = win(a, 0, n, n1, n2);
                    let mut cw_ = win(a, n1, n, n2, n2);
                    herk(
                        false,
                        true,
                        n2,
                        n1,
                        -(one_r),
                        &aw_,
                        ldw(n1),
                        one_r,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, n2, n1, n);
                if (info > 0) {
                    info = (info + n1);
                }
            }
        } else {
            if lower {
                info = potrf_w(kit, a, Uplo::Upper, n1, 0, n1);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n1, n1, n1);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trsm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        cone,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
                {
                    let aw_ = win(a, (n1 * n1), n1, n1, n2);
                    let mut cw_ = win(a, 1, n1, n2, n2);
                    herk(
                        false,
                        false,
                        n2,
                        n1,
                        -(one_r),
                        &aw_,
                        ldw(n1),
                        one_r,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, 1, n1, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, n2, 1, n1);
                if (info > 0) {
                    info = (info + n1);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Upper, n1, (n2 * n2), n2);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (n2 * n2), n2, n1, n1);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trsm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        cone,
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
                {
                    let aw_ = win(a, 0, n2, n2, n1);
                    let mut cw_ = win(a, (n1 * n2), n2, n2, n2);
                    herk(
                        true,
                        false,
                        n2,
                        n1,
                        -(one_r),
                        &aw_,
                        ldw(n2),
                        one_r,
                        &mut cw_,
                        ldw(n2),
                    )?;
                    wput(a, (n1 * n2), n2, n2, n2, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, n2, (n1 * n2), n2);
                if (info > 0) {
                    info = (info + n1);
                }
            }
        }
    } else {
        if normaltransr {
            if lower {
                info = potrf_w(kit, a, Uplo::Lower, k, 1, (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 1, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trsm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut cw_ = win(a, 0, (n + 1), k, k);
                    herk(
                        true,
                        true,
                        k,
                        k,
                        -(one_r),
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, k, 0, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Lower, k, (k + 1), (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trsm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut cw_ = win(a, k, (n + 1), k, k);
                    herk(
                        false,
                        true,
                        k,
                        k,
                        -(one_r),
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, k, (n + 1), k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Upper, k, k, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
            }
        } else {
            if lower {
                info = potrf_w(kit, a, Uplo::Upper, k, (k), k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, k, n1, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trsm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut cw_ = win(a, 0, k, k, k);
                    herk(
                        false,
                        false,
                        k,
                        k,
                        -(one_r),
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, k, 0, k);
                if (info > 0) {
                    info = (info + k);
                }
            } else {
                info = potrf_w(kit, a, Uplo::Upper, k, (k * (k + 1)), k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trsm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut cw_ = win(a, (k * k), k, k, k);
                    herk(
                        true,
                        false,
                        k,
                        k,
                        -(one_r),
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, (k * k), k, k, k, &cw_);
                }
                info = potrf_w(kit, a, Uplo::Lower, k, (k * k), k);
                if (info > 0) {
                    info = (info + k);
                }
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn tftri_cplx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lower: bool,
    diag: Diag,
    n: i32,
    a: &mut [T],
) -> Result<i32> {
    let (zero_r, one_r) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let (mut k, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    if ((n % 2) == 0) {
        k = (n / 2);
        nisodd = false;
    } else {
        nisodd = true;
    }
    if lower {
        n2 = (n / 2);
        n1 = (n - n2);
    } else {
        n1 = (n / 2);
        n2 = (n - n1);
    }
    if nisodd {
        if normaltransr {
            if lower {
                info = trtri_w(kit, a, Uplo::Lower, diag, n1, 0, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n, n1, n1);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        n2,
                        n1,
                        neg(cone),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, n2, n, n);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n, n, n2, n2);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        diag,
                        n2,
                        n1,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Lower, diag, n1, n2, n);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n2, n, n1, n1);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        diag,
                        n1,
                        n2,
                        neg(cone),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, n2, n1, n);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, n1, n, n2, n2);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        n1,
                        n2,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
            }
        } else {
            if lower {
                info = trtri_w(kit, a, Uplo::Upper, diag, n1, 0, n1);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, n1, n1, n1);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        n1,
                        n2,
                        neg(cone),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, n2, 1, n1);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 1, n1, n2, n2);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        diag,
                        n1,
                        n2,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Upper, diag, n1, (n2 * n2), n2);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (n2 * n2), n2, n1, n1);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        diag,
                        n2,
                        n1,
                        neg(cone),
                        &aw_,
                        ldw(n1),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, n2, (n1 * n2), n2);
                if (info > 0) {
                    info = (info + n1);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (n1 * n2), n2, n2, n2);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        n2,
                        n1,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
            }
        }
    } else {
        if normaltransr {
            if lower {
                info = trtri_w(kit, a, Uplo::Lower, diag, k, 1, (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 1, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        neg(cone),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, k, 0, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        diag,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Lower, diag, k, (k + 1), (n + 1));
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        diag,
                        k,
                        k,
                        neg(cone),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Upper, diag, k, k, (n + 1));
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, k, (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
            }
        } else {
            if lower {
                info = trtri_w(kit, a, Uplo::Upper, diag, k, k, k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, k, k, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        neg(cone),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, k, 0, k);
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        diag,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
            } else {
                info = trtri_w(kit, a, Uplo::Upper, diag, k, (k * (k + 1)), k);
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        diag,
                        k,
                        k,
                        neg(cone),
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
                info = trtri_w(kit, a, Uplo::Lower, diag, k, (k * k), k);
                if (info > 0) {
                    info = (info + k);
                }
                if (info > 0) {
                    return Ok(info);
                }
                {
                    let aw_ = win(a, (k * k), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn pftri_cplx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lower: bool,
    n: i32,
    a: &mut [T],
) -> Result<i32> {
    let (zero_r, one_r) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let (mut k, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    info = tftri_cplx::<T, R>(kit, normaltransr, uplo == Uplo::Lower, Diag::NonUnit, n, a)?;
    if (info > 0) {
        return Ok(info);
    }
    if ((n % 2) == 0) {
        k = (n / 2);
        nisodd = false;
    } else {
        nisodd = true;
    }
    if lower {
        n2 = (n / 2);
        n1 = (n - n2);
    } else {
        n1 = (n / 2);
        n2 = (n - n1);
    }
    if nisodd {
        if normaltransr {
            if lower {
                lauum_w(kit, a, Uplo::Lower, n1, 0, n);
                info = 0;
                {
                    let aw_ = win(a, n1, n, n2, n1);
                    let mut cw_ = win(a, 0, n, n1, n1);
                    herk(
                        false,
                        false,
                        n1,
                        n2,
                        one_r,
                        &aw_,
                        ldw(n2),
                        one_r,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, n, n, n2, n2);
                    let mut bw_ = win(a, n1, n, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, n1, n, n2, n1, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, n2, n, n);
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Lower, n1, n2, n);
                info = 0;
                {
                    let aw_ = win(a, 0, n, n1, n2);
                    let mut cw_ = win(a, n2, n, n1, n1);
                    herk(
                        true,
                        false,
                        n1,
                        n2,
                        one_r,
                        &aw_,
                        ldw(n1),
                        one_r,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, n2, n, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, n1, n, n2, n2);
                    let mut bw_ = win(a, 0, n, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n, n1, n2, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, n2, n1, n);
                info = 0;
            }
        } else {
            if lower {
                lauum_w(kit, a, Uplo::Upper, n1, 0, n1);
                info = 0;
                {
                    let aw_ = win(a, (n1 * n1), n1, n1, n2);
                    let mut cw_ = win(a, 0, n1, n1, n1);
                    herk(
                        true,
                        true,
                        n1,
                        n2,
                        one_r,
                        &aw_,
                        ldw(n1),
                        one_r,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, 0, n1, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, 1, n1, n2, n2);
                    let mut bw_ = win(a, (n1 * n1), n1, n1, n2);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        n1,
                        n2,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n1),
                    )?;
                    wput(a, (n1 * n1), n1, n1, n2, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, n2, 1, n1);
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Upper, n1, (n2 * n2), n2);
                info = 0;
                {
                    let aw_ = win(a, 0, n2, n2, n1);
                    let mut cw_ = win(a, (n2 * n2), n2, n1, n1);
                    herk(
                        false,
                        true,
                        n1,
                        n2,
                        one_r,
                        &aw_,
                        ldw(n2),
                        one_r,
                        &mut cw_,
                        ldw(n1),
                    )?;
                    wput(a, (n2 * n2), n2, n1, n1, &cw_);
                }
                {
                    let aw_ = win(a, (n1 * n2), n2, n2, n2);
                    let mut bw_ = win(a, 0, n2, n2, n1);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        n2,
                        n1,
                        cone,
                        &aw_,
                        ldw(n2),
                        &mut bw_,
                        ldw(n2),
                    )?;
                    wput(a, 0, n2, n2, n1, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, n2, (n1 * n2), n2);
                info = 0;
            }
        }
    } else {
        if normaltransr {
            if lower {
                lauum_w(kit, a, Uplo::Lower, k, 1, (n + 1));
                info = 0;
                {
                    let aw_ = win(a, (k + 1), (n + 1), k, k);
                    let mut cw_ = win(a, 1, (n + 1), k, k);
                    herk(
                        false,
                        false,
                        k,
                        k,
                        one_r,
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, 1, (n + 1), k, k, &cw_);
                }
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut bw_ = win(a, (k + 1), (n + 1), k, k);
                    trmm(
                        Side::Left,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, k, 0, (n + 1));
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Lower, k, (k + 1), (n + 1));
                info = 0;
                {
                    let aw_ = win(a, 0, (n + 1), k, k);
                    let mut cw_ = win(a, (k + 1), (n + 1), k, k);
                    herk(
                        true,
                        false,
                        k,
                        k,
                        one_r,
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, (k + 1), (n + 1), k, k, &cw_);
                }
                {
                    let aw_ = win(a, k, (n + 1), k, k);
                    let mut bw_ = win(a, 0, (n + 1), k, k);
                    trmm(
                        Side::Right,
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, (n + 1), k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Upper, k, k, (n + 1));
                info = 0;
            }
        } else {
            if lower {
                lauum_w(kit, a, Uplo::Upper, k, k, k);
                info = 0;
                {
                    let aw_ = win(a, (k * (k + 1)), k, k, k);
                    let mut cw_ = win(a, k, k, k, k);
                    herk(
                        true,
                        true,
                        k,
                        k,
                        one_r,
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, k, k, k, k, &cw_);
                }
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut bw_ = win(a, (k * (k + 1)), k, k, k);
                    trmm(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, k, 0, k);
                info = 0;
            } else {
                lauum_w(kit, a, Uplo::Upper, k, (k * (k + 1)), k);
                info = 0;
                {
                    let aw_ = win(a, 0, k, k, k);
                    let mut cw_ = win(a, (k * (k + 1)), k, k, k);
                    herk(
                        false,
                        true,
                        k,
                        k,
                        one_r,
                        &aw_,
                        ldw(k),
                        one_r,
                        &mut cw_,
                        ldw(k),
                    )?;
                    wput(a, (k * (k + 1)), k, k, k, &cw_);
                }
                {
                    let aw_ = win(a, (k * k), k, k, k);
                    let mut bw_ = win(a, 0, k, k, k);
                    trmm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        k,
                        k,
                        cone,
                        &aw_,
                        ldw(k),
                        &mut bw_,
                        ldw(k),
                    )?;
                    wput(a, 0, k, k, k, &bw_);
                }
                lauum_w(kit, a, Uplo::Lower, k, (k * k), k);
                info = 0;
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn pftrs_cplx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &[T],
    b: &mut [T],
    ldb: i32,
) -> Result<i32> {
    let (zero_r, one_r) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let mut info = (0i32);
    let lower = uplo == Uplo::Lower;
    if lower {
        tfsm_cplx::<T, R>(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            true,
            Diag::NonUnit,
            n,
            nrhs,
            cone,
            a,
            b,
            ldb,
        )?;
        tfsm_cplx::<T, R>(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            false,
            Diag::NonUnit,
            n,
            nrhs,
            cone,
            a,
            b,
            ldb,
        )?;
    } else {
        tfsm_cplx::<T, R>(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            false,
            Diag::NonUnit,
            n,
            nrhs,
            cone,
            a,
            b,
            ldb,
        )?;
        tfsm_cplx::<T, R>(
            kit,
            normaltransr,
            true,
            uplo == Uplo::Lower,
            true,
            Diag::NonUnit,
            n,
            nrhs,
            cone,
            a,
            b,
            ldb,
        )?;
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn tfsm_cplx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T>,
    normaltransr: bool,
    lside: bool,
    lower: bool,
    notrans: bool,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: T,
    a: &[T],
    b: &mut [T],
    ldb: i32,
) -> Result<i32> {
    let (zero_r, one_r) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let (mut m1, mut m2, mut n1, mut n2, mut k, mut i, mut j, mut misodd, mut nisodd, mut info) =
        (0i32, 0i32, 0i32, 0i32, 0i32, 0i32, 0i32, false, false, 0i32);
    if lside {
        if ((m % 2) == 0) {
            misodd = false;
            k = (m / 2);
        } else {
            misodd = true;
            if lower {
                m2 = (m / 2);
                m1 = (m - m2);
            } else {
                m1 = (m / 2);
                m2 = (m - m1);
            }
        }
        if misodd {
            if normaltransr {
                if lower {
                    if notrans {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                            {
                                let aw_ = win(a, m1, m, m2, m1);
                                let bw_ = win(b, 0, ldb, m1, n);
                                let mut cw_ = win(b, m1, ldb, m2, n);
                                gemm(
                                    Trans::NoTranspose,
                                    Trans::NoTranspose,
                                    m2,
                                    n,
                                    m1,
                                    neg(cone),
                                    &aw_,
                                    ldw(m2),
                                    &bw_,
                                    ldw(m1),
                                    alpha,
                                    &mut cw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &cw_);
                            }
                            {
                                let aw_ = win(a, m, m, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::ConjugateTranspose,
                                    diag,
                                    m2,
                                    n,
                                    cone,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                        }
                    } else {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::ConjugateTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, m, m, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::NoTranspose,
                                    diag,
                                    m2,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                            {
                                let aw_ = win(a, m1, m, m2, m1);
                                let bw_ = win(b, m1, ldb, m2, n);
                                let mut cw_ = win(b, 0, ldb, m1, n);
                                gemm(
                                    Trans::ConjugateTranspose,
                                    Trans::NoTranspose,
                                    m1,
                                    n,
                                    m2,
                                    neg(cone),
                                    &aw_,
                                    ldw(m2),
                                    &bw_,
                                    ldw(m2),
                                    alpha,
                                    &mut cw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &cw_);
                            }
                            {
                                let aw_ = win(a, 0, m, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::ConjugateTranspose,
                                    diag,
                                    m1,
                                    n,
                                    cone,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, m2, m, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m1,
                                n,
                                alpha,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m, m1, m2);
                            let bw_ = win(b, 0, ldb, m1, n);
                            let mut cw_ = win(b, m1, ldb, m2, n);
                            gemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                m2,
                                n,
                                m1,
                                neg(cone),
                                &aw_,
                                ldw(m1),
                                &bw_,
                                ldw(m1),
                                alpha,
                                &mut cw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &cw_);
                        }
                        {
                            let aw_ = win(a, m1, m, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m2,
                                n,
                                cone,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, m1, m, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m2,
                                n,
                                alpha,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m, m1, m2);
                            let bw_ = win(b, m1, ldb, m2, n);
                            let mut cw_ = win(b, 0, ldb, m1, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m1,
                                n,
                                m2,
                                neg(cone),
                                &aw_,
                                ldw(m1),
                                &bw_,
                                ldw(m2),
                                alpha,
                                &mut cw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &cw_);
                        }
                        {
                            let aw_ = win(a, m2, m, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m1,
                                n,
                                cone,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::ConjugateTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::ConjugateTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                            {
                                let aw_ = win(a, (m1 * m1), m1, m1, m2);
                                let bw_ = win(b, 0, ldb, m1, n);
                                let mut cw_ = win(b, m1, ldb, m2, n);
                                gemm(
                                    Trans::ConjugateTranspose,
                                    Trans::NoTranspose,
                                    m2,
                                    n,
                                    m1,
                                    neg(cone),
                                    &aw_,
                                    ldw(m1),
                                    &bw_,
                                    ldw(m1),
                                    alpha,
                                    &mut cw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &cw_);
                            }
                            {
                                let aw_ = win(a, 1, m1, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::NoTranspose,
                                    diag,
                                    m2,
                                    n,
                                    cone,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                        }
                    } else {
                        if (m == 1) {
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        } else {
                            {
                                let aw_ = win(a, 1, m1, m2, m2);
                                let mut bw_ = win(b, m1, ldb, m2, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Lower,
                                    Trans::ConjugateTranspose,
                                    diag,
                                    m2,
                                    n,
                                    alpha,
                                    &aw_,
                                    ldw(m2),
                                    &mut bw_,
                                    ldw(m2),
                                )?;
                                wput(b, m1, ldb, m2, n, &bw_);
                            }
                            {
                                let aw_ = win(a, (m1 * m1), m1, m1, m2);
                                let bw_ = win(b, m1, ldb, m2, n);
                                let mut cw_ = win(b, 0, ldb, m1, n);
                                gemm(
                                    Trans::NoTranspose,
                                    Trans::NoTranspose,
                                    m1,
                                    n,
                                    m2,
                                    neg(cone),
                                    &aw_,
                                    ldw(m1),
                                    &bw_,
                                    ldw(m2),
                                    alpha,
                                    &mut cw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &cw_);
                            }
                            {
                                let aw_ = win(a, 0, m1, m1, m1);
                                let mut bw_ = win(b, 0, ldb, m1, n);
                                trsm(
                                    Side::Left,
                                    Uplo::Upper,
                                    Trans::NoTranspose,
                                    diag,
                                    m1,
                                    n,
                                    cone,
                                    &aw_,
                                    ldw(m1),
                                    &mut bw_,
                                    ldw(m1),
                                )?;
                                wput(b, 0, ldb, m1, n, &bw_);
                            }
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, (m2 * m2), m2, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m1,
                                n,
                                alpha,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m2, m2, m1);
                            let bw_ = win(b, 0, ldb, m1, n);
                            let mut cw_ = win(b, m1, ldb, m2, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m2,
                                n,
                                m1,
                                neg(cone),
                                &aw_,
                                ldw(m2),
                                &bw_,
                                ldw(m1),
                                alpha,
                                &mut cw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (m1 * m2), m2, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m2,
                                n,
                                cone,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (m1 * m2), m2, m2, m2);
                            let mut bw_ = win(b, m1, ldb, m2, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m2,
                                n,
                                alpha,
                                &aw_,
                                ldw(m2),
                                &mut bw_,
                                ldw(m2),
                            )?;
                            wput(b, m1, ldb, m2, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, m2, m2, m1);
                            let bw_ = win(b, m1, ldb, m2, n);
                            let mut cw_ = win(b, 0, ldb, m1, n);
                            gemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                m1,
                                n,
                                m2,
                                neg(cone),
                                &aw_,
                                ldw(m2),
                                &bw_,
                                ldw(m2),
                                alpha,
                                &mut cw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (m2 * m2), m2, m1, m1);
                            let mut bw_ = win(b, 0, ldb, m1, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m1,
                                n,
                                cone,
                                &aw_,
                                ldw(m1),
                                &mut bw_,
                                ldw(m1),
                            )?;
                            wput(b, 0, ldb, m1, n, &bw_);
                        }
                    }
                }
            }
        } else {
            if normaltransr {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 1, (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, 1, (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, k, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, k, (m + 1), k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, (m + 1), k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (m + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                } else {
                    if !(notrans) {
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let bw_ = win(b, 0, ldb, k, n);
                            let mut cw_ = win(b, k, ldb, k, n);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, k, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                k,
                                n,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, k, ldb, k, n, &bw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let bw_ = win(b, k, ldb, k, n);
                            let mut cw_ = win(b, 0, ldb, k, n);
                            gemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                k,
                                n,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(k),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &cw_);
                        }
                        {
                            let aw_ = win(a, (k * (k + 1)), k, k, k);
                            let mut bw_ = win(b, 0, ldb, k, n);
                            trsm(
                                Side::Left,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                k,
                                n,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(k),
                            )?;
                            wput(b, 0, ldb, k, n, &bw_);
                        }
                    }
                }
            }
        }
    } else {
        if ((n % 2) == 0) {
            nisodd = false;
            k = (n / 2);
        } else {
            nisodd = true;
            if lower {
                n2 = (n / 2);
                n1 = (n - n2);
            } else {
                n1 = (n / 2);
                n2 = (n - n1);
            }
        }
        if nisodd {
            if normaltransr {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, n, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, n1, n, n2, n1);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n1,
                                n2,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                cone,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, n1, n, n2, n1);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                n2,
                                n1,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, n, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                cone,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, n2, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, 0, n, n1, n2);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n2,
                                n1,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, n1, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                cone,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, n1, n, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, 0, n, n1, n2);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                n1,
                                n2,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, n2, n, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                cone,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 1, n1, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, (n1 * n1), n1, n1, n2);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                n1,
                                n2,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, n1, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n1,
                                cone,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 0, n1, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, (n1 * n1), n1, n1, n2);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n2,
                                n1,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n1),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, 1, n1, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n2,
                                cone,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, (n2 * n2), n2, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n1,
                                alpha,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, n1);
                            let bw_ = win(a, 0, n2, n2, n1);
                            let mut cw_ = win(b, (n1 * ldb), ldb, m, n2);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                n2,
                                n1,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &cw_);
                        }
                        {
                            let aw_ = win(a, (n1 * n2), n2, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n2,
                                cone,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (n1 * n2), n2, n2, n2);
                            let mut bw_ = win(b, (n1 * ldb), ldb, m, n2);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                n2,
                                alpha,
                                &aw_,
                                ldw(n2),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (n1 * ldb), ldb, m, n2, &bw_);
                        }
                        {
                            let aw_ = win(b, (n1 * ldb), ldb, m, n2);
                            let bw_ = win(a, 0, n2, n2, n1);
                            let mut cw_ = win(b, 0, ldb, m, n1);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                n1,
                                n2,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(n2),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &cw_);
                        }
                        {
                            let aw_ = win(a, (n2 * n2), n2, n1, n1);
                            let mut bw_ = win(b, 0, ldb, m, n1);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                n1,
                                cone,
                                &aw_,
                                ldw(n1),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, n1, &bw_);
                        }
                    }
                }
            }
        } else {
            if normaltransr {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 0, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, 1, (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, 1, (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, 0, (n + 1), k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, k, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, k, (n + 1), k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, 0, (n + 1), k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, (k + 1), (n + 1), k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    }
                }
            } else {
                if lower {
                    if notrans {
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, k, k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, 0, k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    }
                } else {
                    if notrans {
                        {
                            let aw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, 0, ldb, m, k);
                            let bw_ = win(a, 0, k, k, k);
                            let mut cw_ = win(b, (k * ldb), ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                    } else {
                        {
                            let aw_ = win(a, (k * k), k, k, k);
                            let mut bw_ = win(b, (k * ldb), ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Lower,
                                Trans::NoTranspose,
                                diag,
                                m,
                                k,
                                alpha,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, (k * ldb), ldb, m, k, &bw_);
                        }
                        {
                            let aw_ = win(b, (k * ldb), ldb, m, k);
                            let bw_ = win(a, 0, k, k, k);
                            let mut cw_ = win(b, 0, ldb, m, k);
                            gemm(
                                Trans::NoTranspose,
                                Trans::NoTranspose,
                                m,
                                k,
                                k,
                                neg(cone),
                                &aw_,
                                ldw(m),
                                &bw_,
                                ldw(k),
                                alpha,
                                &mut cw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &cw_);
                        }
                        {
                            let aw_ = win(a, ((k + 1) * k), k, k, k);
                            let mut bw_ = win(b, 0, ldb, m, k);
                            trsm(
                                Side::Right,
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                diag,
                                m,
                                k,
                                cone,
                                &aw_,
                                ldw(k),
                                &mut bw_,
                                ldw(m),
                            )?;
                            wput(b, 0, ldb, m, k, &bw_);
                        }
                    }
                }
            }
        }
    }
    Ok(info)
}

#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    clippy::fn_params_excessive_bools,
    clippy::assign_op_pattern
)]
fn sfrk_cplx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    normaltransr: bool,
    lower: bool,
    notrans: bool,
    n: i32,
    k: i32,
    alpha: R,
    a: &[T],
    lda: i32,
    beta: R,
    c: &mut [T],
) -> Result<i32> {
    let (zero_r, one_r) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let (mut nk, mut n1, mut n2, mut nisodd, mut info) = (0i32, 0i32, 0i32, false, 0i32);
    let (calpha, cbeta) = (T::from_real(alpha), T::from_real(beta));
    if ((n % 2) == 0) {
        nisodd = false;
        nk = (n / 2);
    } else {
        nisodd = true;
        if lower {
            n2 = (n / 2);
            n1 = (n - n2);
        } else {
            n1 = (n / 2);
            n2 = (n - n1);
        }
    }
    if nisodd {
        if normaltransr {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, 0, n, n1, n1);
                        herk(
                            true,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, ((n + 1) - 1), n, n2, n2);
                        herk(
                            true,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let bw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n1);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            n2,
                            n1,
                            k,
                            calpha,
                            &aw_,
                            ldw(n2),
                            &bw_,
                            ldw(n1),
                            cbeta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n1, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, 0, n, n1, n1);
                        herk(
                            false,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, ((n + 1) - 1), n, n2, n2);
                        herk(
                            false,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let bw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n1);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            n2,
                            n1,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n1, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, ((n2 + 1) - 1), n, n1, n1);
                        herk(
                            true,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, ((n2 + 1) - 1), n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (n2 - 1), lda, n2, k);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n2);
                        herk(
                            true,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let bw_ = win(a, (n2 - 1), lda, n2, k);
                        let mut cw_ = win(c, 0, n, n1, n2);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            n1,
                            n2,
                            k,
                            calpha,
                            &aw_,
                            ldw(n1),
                            &bw_,
                            ldw(n2),
                            cbeta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n2, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, ((n2 + 1) - 1), n, n1, n1);
                        herk(
                            false,
                            false,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, ((n2 + 1) - 1), n, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n2 - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, ((n1 + 1) - 1), n, n2, n2);
                        herk(
                            false,
                            true,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, ((n1 + 1) - 1), n, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let bw_ = win(a, ((n2 - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, 0, n, n1, n2);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            n1,
                            n2,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n, n1, n2, &cw_);
                    }
                }
            }
        } else {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, 0, n1, n1, n1);
                        herk(
                            true,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n1, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, (2 - 1), n1, n2, n2);
                        herk(
                            true,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (2 - 1), n1, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let bw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, (((n1 * n1) + 1) - 1), n1, n1, n2);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            n1,
                            n2,
                            k,
                            calpha,
                            &aw_,
                            ldw(n1),
                            &bw_,
                            ldw(n2),
                            cbeta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n1 * n1) + 1) - 1), n1, n1, n2, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, 0, n1, n1, n1);
                        herk(
                            false,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, 0, n1, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, (2 - 1), n1, n2, n2);
                        herk(
                            false,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (2 - 1), n1, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let bw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, (((n1 * n1) + 1) - 1), n1, n1, n2);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            n1,
                            n2,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n1 * n1) + 1) - 1), n1, n1, n2, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, (((n2 * n2) + 1) - 1), n2, n1, n1);
                        herk(
                            true,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(n1),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n2 * n2) + 1) - 1), n2, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let mut cw_ = win(c, (((n1 * n2) + 1) - 1), n2, n2, n2);
                        herk(
                            true,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(n2),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (((n1 * n2) + 1) - 1), n2, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, ((n1 + 1) - 1), lda, n2, k);
                        let bw_ = win(a, 0, lda, n1, k);
                        let mut cw_ = win(c, 0, n2, n2, n1);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            n2,
                            n1,
                            k,
                            calpha,
                            &aw_,
                            ldw(n2),
                            &bw_,
                            ldw(n1),
                            cbeta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, 0, n2, n2, n1, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, (((n2 * n2) + 1) - 1), n2, n1, n1);
                        herk(
                            false,
                            true,
                            n1,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n1),
                        )?;
                        wput(c, (((n2 * n2) + 1) - 1), n2, n1, n1, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let mut cw_ = win(c, (((n1 * n2) + 1) - 1), n2, n2, n2);
                        herk(
                            false,
                            false,
                            n2,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, (((n1 * n2) + 1) - 1), n2, n2, n2, &cw_);
                    }
                    {
                        let aw_ = win(a, (((n1 + 1) - 1) * lda), lda, k, n2);
                        let bw_ = win(a, 0, lda, k, n1);
                        let mut cw_ = win(c, 0, n2, n2, n1);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            n2,
                            n1,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(n2),
                        )?;
                        wput(c, 0, n2, n2, n1, &cw_);
                    }
                }
            }
        }
    } else {
        if normaltransr {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, (2 - 1), (n + 1), nk, nk);
                        herk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (2 - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        herk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let bw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, (2 - 1), (n + 1), nk, nk);
                        herk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (2 - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        herk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let bw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        herk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, ((nk + 1) - 1), (n + 1), nk, nk);
                        herk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let bw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, ((nk + 2) - 1), (n + 1), nk, nk);
                        herk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 2) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, ((nk + 1) - 1), (n + 1), nk, nk);
                        herk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), (n + 1), nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let bw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, 0, (n + 1), nk, nk);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, (n + 1), nk, nk, &cw_);
                    }
                }
            }
        } else {
            if lower {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, ((nk + 1) - 1), nk, nk, nk);
                        herk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        herk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let bw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, ((nk + 1) - 1), nk, nk, nk);
                        herk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((nk + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        herk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let bw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, ((((nk + 1) * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                }
            } else {
                if notrans {
                    {
                        let aw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk);
                        herk(
                            true,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let mut cw_ = win(c, (((nk * nk) + 1) - 1), nk, nk, nk);
                        herk(
                            true,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(nk),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, ((nk + 1) - 1), lda, nk, k);
                        let bw_ = win(a, 0, lda, nk, k);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        gemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(nk),
                            &bw_,
                            ldw(nk),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                } else {
                    {
                        let aw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk);
                        herk(
                            false,
                            true,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * (nk + 1)) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let mut cw_ = win(c, (((nk * nk) + 1) - 1), nk, nk, nk);
                        herk(
                            false,
                            false,
                            nk,
                            k,
                            alpha,
                            &aw_,
                            ldw(k),
                            beta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, (((nk * nk) + 1) - 1), nk, nk, nk, &cw_);
                    }
                    {
                        let aw_ = win(a, (((nk + 1) - 1) * lda), lda, k, nk);
                        let bw_ = win(a, 0, lda, k, nk);
                        let mut cw_ = win(c, 0, nk, nk, nk);
                        gemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            nk,
                            nk,
                            k,
                            calpha,
                            &aw_,
                            ldw(k),
                            &bw_,
                            ldw(k),
                            cbeta,
                            &mut cw_,
                            ldw(nk),
                        )?;
                        wput(c, 0, nk, nk, nk, &cw_);
                    }
                }
            }
        }
    }
    Ok(info)
}

#[allow(clippy::wildcard_imports)]
mod real_s {
    use super::*;
    rfp_driver!(
        /// Real Single Precision implementation of `pftrf`
        spftrf,
        spftri,
        spftrs,
        stftri,
        stfsm,
        f32,
        false,
        spotrf,
        "STRTRI",
        "SLAUUM",
        pftrf_real,
        pftri_real,
        pftrs_real,
        tftri_real,
        tfsm_real
    );
}
#[allow(clippy::wildcard_imports)]
mod real_d {
    use super::*;
    rfp_driver!(
        /// Real Double Precision implementation of `pftrf`
        dpftrf,
        dpftri,
        dpftrs,
        dtftri,
        dtfsm,
        f64,
        false,
        dpotrf,
        "DTRTRI",
        "DLAUUM",
        pftrf_real,
        pftri_real,
        pftrs_real,
        tftri_real,
        tfsm_real
    );
}
#[allow(clippy::wildcard_imports)]
mod cplx_c {
    use super::*;
    rfp_driver!(
        /// Complex Single Precision implementation of `pftrf`
        cpftrf,
        cpftri,
        cpftrs,
        ctftri,
        ctfsm,
        Complex<f32>,
        true,
        cpotrf,
        "CTRTRI",
        "CLAUUM",
        pftrf_cplx,
        pftri_cplx,
        pftrs_cplx,
        tftri_cplx,
        tfsm_cplx,
        f32
    );
}
#[allow(clippy::wildcard_imports)]
mod cplx_z {
    use super::*;
    rfp_driver!(
        /// Complex Double Precision implementation of `pftrf`
        zpftrf,
        zpftri,
        zpftrs,
        ztftri,
        ztfsm,
        Complex<f64>,
        true,
        zpotrf,
        "ZTRTRI",
        "ZLAUUM",
        pftrf_cplx,
        pftri_cplx,
        pftrs_cplx,
        tftri_cplx,
        tfsm_cplx,
        f64
    );
}
pub use cplx_c::{cpftrf, cpftri, cpftrs, ctfsm, ctftri};
pub use cplx_z::{zpftrf, zpftri, zpftrs, ztfsm, ztftri};
pub use real_d::{dpftrf, dpftri, dpftrs, dtfsm, dtftri};
pub use real_s::{spftrf, spftri, spftrs, stfsm, stftri};

macro_rules! sfrk_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $cx:expr, $f:ident $(, $g:ty)?) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            transr: Trans, uplo: Uplo, trans: Trans, n: i32, k: i32, alpha: $r, a: &FortranArray<$t>, lda: i32,
            beta: $r, c: &mut FortranArray<$t>,
        ) -> Result<()> {
            let normal = check_transr($cx, transr)?;
            let tr_ok = trans == Trans::NoTranspose || trans == (if $cx { Trans::ConjugateTranspose } else { Trans::Transpose });
            let notrans = trans == Trans::NoTranspose;
            let nrowa = if notrans { n } else { k };
            if !tr_ok {
                return Err(LapackError::invalid_argument(3, "TRANS must be N or T (C for complex)"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(4, "N must be non-negative"));
            } else if k < 0 {
                return Err(LapackError::invalid_argument(5, "K must be non-negative"));
            } else if lda < 1.max(nrowa) {
                return Err(LapackError::invalid_argument(8, "LDA must be at least max(1, NROWA)"));
            }
            let (zero, one) = (<$r as num_core::Zero>::zero(), <$r as num_core::One>::one());
            if n == 0 || ((alpha == zero || k == 0) && beta == one) {
                return Ok(());
            }
            if alpha == zero && beta == zero {
                for v in &mut c.get_data_mut()[..(n * (n + 1) / 2) as usize] {
                    *v = <$t as num_core::Zero>::zero();
                }
                return Ok(());
            }
            $f $(::<$t, $g>)? (normal, uplo == Uplo::Lower, notrans, n, k, alpha, a.get_data(), lda, beta, c.get_data_mut())
                .map(|_| ())
        }
    };
}

sfrk_wrapper!(
    /// Real Single Precision implementation of `sfrk`
    ssfrk,
    f32,
    f32,
    false,
    sfrk_real
);
sfrk_wrapper!(
    /// Real Double Precision implementation of `sfrk`
    dsfrk,
    f64,
    f64,
    false,
    sfrk_real
);
sfrk_wrapper!(
    /// Complex Single Precision implementation of `hfrk`
    chfrk,
    Complex<f32>,
    f32,
    true,
    sfrk_cplx,
    f32
);
sfrk_wrapper!(
    /// Complex Double Precision implementation of `hfrk`
    zhfrk,
    Complex<f64>,
    f64,
    true,
    sfrk_cplx,
    f64
);
