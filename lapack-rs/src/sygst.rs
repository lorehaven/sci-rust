//! Reduces a symmetric-definite generalized eigenproblem to standard form
//! (blocked).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sygst` reduces a real symmetric-definite (complex Hermitian-definite)
//! generalized eigenproblem to standard form, using the Cholesky factor of
//! `B` computed by [`crate::potrf`] — see [`crate::sygs2`] for the three
//! problem types. It processes the matrix in `ilaenv`-sized panels, calling
//! `sygs2` on the diagonal blocks and Level 3 BLAS for the rest.
//!
//! The real forms are `ssygst`/`dsygst`; the complex ones `chegst`/`zhegst`.
//!
//! # Arguments
//! - `itype`: The problem type, 1, 2 or 3.
//! - `uplo`: Which triangle of `A` and of the factor in `B` is stored.
//! - `n`: The order of `A` and `B`.
//! - `a`, `lda`: `[in,out]` the matrix; overwritten by the reduced matrix.
//! - `b`, `ldb`: The triangular factor from the Cholesky factorization of `B`.
//!
//! # Errors
//! Validates `itype` (1), `n` (3), `lda` (5) and `ldb` (7).

#![allow(
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::explicit_counter_loop,
    clippy::missing_const_for_fn,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_ref_mut,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fortran_array::prelude::*;

use crate::blas::symm::symm;
use crate::blas::trmm::trmm;
use crate::blas::trsm::trsm;
use crate::error::Result;
use crate::helpers::blocks::{blk, put_block};
use crate::helpers::ops::r2k;
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::sygs2::{check, sygs2_slices};

macro_rules! sygst_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $ilaname:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
        ) -> Result<()> {
            sygst(itype, uplo, n, a, lda, b, ldb, $herm, $ilaname)
        }
    };
}

sygst_wrapper!(
    /// Real Single Precision implementation of sygst
    ssygst,
    f32,
    false,
    "SSYGST"
);
sygst_wrapper!(
    /// Real Double Precision implementation of sygst
    dsygst,
    f64,
    false,
    "DSYGST"
);
sygst_wrapper!(
    /// Complex Single Precision implementation of hegst
    chegst,
    num_core::complex::Complex<f32>,
    true,
    "CHEGST"
);
sygst_wrapper!(
    /// Complex Double Precision implementation of hegst
    zhegst,
    num_core::complex::Complex<f64>,
    true,
    "ZHEGST"
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]
pub(crate) fn sygst<T: Scalar + Number + core::ops::Neg<Output = T>>(
    itype: i32,
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    b: &FortranArray<T>,
    ldb: i32,
    herm: bool,
    ilaname: &str,
) -> Result<()> {
    check(itype, n, lda, ldb)?;
    if n == 0 {
        return Ok(());
    }
    let upper = uplo == Uplo::Upper;
    let nb = ilaenv(1, ilaname, if upper { "U" } else { "L" }, n, -1, -1, -1);
    let (lda_u, ldb_u) = (lda as usize, ldb as usize);
    let bd = b.get_data();
    let ad = a.get_data_mut();
    if nb <= 1 || nb >= n {
        sygs2_slices(itype, upper, n as usize, ad, 0, lda_u, bd, 0, ldb_u, herm);
        return Ok(());
    }
    let (one, half) = (
        T::one(),
        T::from_real(<T::Real as num_core::NumCast>::from(0.5).expect("0.5 is representable")),
    );
    let (one_r, mone) = (<T::Real as num_core::One>::one(), -T::one());
    let conj_t = Trans::ConjugateTranspose;
    let (n_, nbu) = (n as usize, nb as usize);
    let ix = |i: usize, j: usize, ld: usize| i + j * ld; // 0-based (i, j)
    let mut k = 0usize; // 0-based K-1
    while k < n_ {
        let kb = (n_ - k).min(nbu);
        let rest = n_ - k - kb; // N-K-KB+1
        let kbi = kb as i32;
        let resti = rest as i32;
        let ki = k as i32; // K-1
        let akk = ix(k, k, lda_u);
        let bkk = ix(k, k, ldb_u);
        if itype == 1 {
            if upper {
                sygs2_slices(itype, true, kb, ad, akk, lda_u, bd, bkk, ldb_u, herm);
                if rest > 0 {
                    let (akb, bkb) = (ix(k, k + kb, lda_u), ix(k, k + kb, ldb_u));
                    let (bd_kk, ld_b) = blk(bd, bkk, ldb_u, kb, kb);
                    let (a_kk, ld_a) = blk(ad, akk, lda_u, kb, kb);
                    let (b_r, ld_br) = blk(bd, bkb, ldb_u, kb, rest);
                    let (mut a_r, ld_ar) = blk(ad, akb, lda_u, kb, rest);
                    trsm(
                        Side::Left,
                        uplo,
                        conj_t,
                        Diag::NonUnit,
                        kbi,
                        resti,
                        one,
                        &bd_kk,
                        ld_b,
                        &mut a_r,
                        ld_ar,
                    )?;
                    symm(
                        herm,
                        Side::Left,
                        uplo,
                        kbi,
                        resti,
                        -half,
                        &a_kk,
                        ld_a,
                        &b_r,
                        ld_br,
                        one,
                        &mut a_r,
                        ld_ar,
                    )?;
                    let aoff22 = ix(k + kb, k + kb, lda_u);
                    let (mut a22, ld22) = blk(ad, aoff22, lda_u, rest, rest);
                    r2k(
                        herm, false, true, resti, kbi, mone, &a_r, ld_ar, &b_r, ld_br, one_r,
                        &mut a22, ld22,
                    )?;
                    put_block(ad, aoff22, lda_u, rest, rest, &a22);
                    symm(
                        herm,
                        Side::Left,
                        uplo,
                        kbi,
                        resti,
                        -half,
                        &a_kk,
                        ld_a,
                        &b_r,
                        ld_br,
                        one,
                        &mut a_r,
                        ld_ar,
                    )?;
                    let (b22, ldb22) = blk(bd, ix(k + kb, k + kb, ldb_u), ldb_u, rest, rest);
                    trsm(
                        Side::Right,
                        uplo,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        kbi,
                        resti,
                        one,
                        &b22,
                        ldb22,
                        &mut a_r,
                        ld_ar,
                    )?;
                    put_block(ad, akb, lda_u, kb, rest, &a_r);
                }
            } else {
                sygs2_slices(itype, false, kb, ad, akk, lda_u, bd, bkk, ldb_u, herm);
                if rest > 0 {
                    let (abk, bbk) = (ix(k + kb, k, lda_u), ix(k + kb, k, ldb_u));
                    let (b_kk, ld_b) = blk(bd, bkk, ldb_u, kb, kb);
                    let (a_kk, ld_a) = blk(ad, akk, lda_u, kb, kb);
                    let (b_r, ld_br) = blk(bd, bbk, ldb_u, rest, kb);
                    let (mut a_r, ld_ar) = blk(ad, abk, lda_u, rest, kb);
                    trsm(
                        Side::Right,
                        uplo,
                        conj_t,
                        Diag::NonUnit,
                        resti,
                        kbi,
                        one,
                        &b_kk,
                        ld_b,
                        &mut a_r,
                        ld_ar,
                    )?;
                    symm(
                        herm,
                        Side::Right,
                        uplo,
                        resti,
                        kbi,
                        -half,
                        &a_kk,
                        ld_a,
                        &b_r,
                        ld_br,
                        one,
                        &mut a_r,
                        ld_ar,
                    )?;
                    let aoff22 = ix(k + kb, k + kb, lda_u);
                    let (mut a22, ld22) = blk(ad, aoff22, lda_u, rest, rest);
                    r2k(
                        herm, true, false, resti, kbi, mone, &a_r, ld_ar, &b_r, ld_br, one_r,
                        &mut a22, ld22,
                    )?;
                    put_block(ad, aoff22, lda_u, rest, rest, &a22);
                    symm(
                        herm,
                        Side::Right,
                        uplo,
                        resti,
                        kbi,
                        -half,
                        &a_kk,
                        ld_a,
                        &b_r,
                        ld_br,
                        one,
                        &mut a_r,
                        ld_ar,
                    )?;
                    let (b22, ldb22) = blk(bd, ix(k + kb, k + kb, ldb_u), ldb_u, rest, rest);
                    trsm(
                        Side::Left,
                        uplo,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        resti,
                        kbi,
                        one,
                        &b22,
                        ldb22,
                        &mut a_r,
                        ld_ar,
                    )?;
                    put_block(ad, abk, lda_u, rest, kb, &a_r);
                }
            }
        } else if upper {
            let (a1k, b1k) = (ix(0, k, lda_u), ix(0, k, ldb_u));
            let (b11, ldb11) = blk(bd, 0, ldb_u, k, k);
            let (mut a_c, ld_ac) = blk(ad, a1k, lda_u, k, kb);
            trmm(
                Side::Left,
                uplo,
                Trans::NoTranspose,
                Diag::NonUnit,
                ki,
                kbi,
                one,
                &b11,
                ldb11,
                &mut a_c,
                ld_ac,
            )?;
            let (a_kk, ld_a) = blk(ad, akk, lda_u, kb, kb);
            let (b_c, ld_bc) = blk(bd, b1k, ldb_u, k, kb);
            symm(
                herm,
                Side::Right,
                uplo,
                ki,
                kbi,
                half,
                &a_kk,
                ld_a,
                &b_c,
                ld_bc,
                one,
                &mut a_c,
                ld_ac,
            )?;
            let (mut a11, ld11) = blk(ad, 0, lda_u, k, k);
            r2k(
                herm, true, true, ki, kbi, one, &a_c, ld_ac, &b_c, ld_bc, one_r, &mut a11, ld11,
            )?;
            put_block(ad, 0, lda_u, k, k, &a11);
            symm(
                herm,
                Side::Right,
                uplo,
                ki,
                kbi,
                half,
                &a_kk,
                ld_a,
                &b_c,
                ld_bc,
                one,
                &mut a_c,
                ld_ac,
            )?;
            let (b_kk, ld_bkk) = blk(bd, bkk, ldb_u, kb, kb);
            trmm(
                Side::Right,
                uplo,
                conj_t,
                Diag::NonUnit,
                ki,
                kbi,
                one,
                &b_kk,
                ld_bkk,
                &mut a_c,
                ld_ac,
            )?;
            put_block(ad, a1k, lda_u, k, kb, &a_c);
            sygs2_slices(itype, true, kb, ad, akk, lda_u, bd, bkk, ldb_u, herm);
        } else {
            let (ak1, bk1) = (ix(k, 0, lda_u), ix(k, 0, ldb_u));
            let (b11, ldb11) = blk(bd, 0, ldb_u, k, k);
            let (mut a_r, ld_ar) = blk(ad, ak1, lda_u, kb, k);
            trmm(
                Side::Right,
                uplo,
                Trans::NoTranspose,
                Diag::NonUnit,
                kbi,
                ki,
                one,
                &b11,
                ldb11,
                &mut a_r,
                ld_ar,
            )?;
            let (a_kk, ld_a) = blk(ad, akk, lda_u, kb, kb);
            let (b_r, ld_br) = blk(bd, bk1, ldb_u, kb, k);
            symm(
                herm,
                Side::Left,
                uplo,
                kbi,
                ki,
                half,
                &a_kk,
                ld_a,
                &b_r,
                ld_br,
                one,
                &mut a_r,
                ld_ar,
            )?;
            let (mut a11, ld11) = blk(ad, 0, lda_u, k, k);
            r2k(
                herm, false, false, ki, kbi, one, &a_r, ld_ar, &b_r, ld_br, one_r, &mut a11, ld11,
            )?;
            put_block(ad, 0, lda_u, k, k, &a11);
            symm(
                herm,
                Side::Left,
                uplo,
                kbi,
                ki,
                half,
                &a_kk,
                ld_a,
                &b_r,
                ld_br,
                one,
                &mut a_r,
                ld_ar,
            )?;
            let (b_kk, ld_bkk) = blk(bd, bkk, ldb_u, kb, kb);
            trmm(
                Side::Left,
                uplo,
                conj_t,
                Diag::NonUnit,
                kbi,
                ki,
                one,
                &b_kk,
                ld_bkk,
                &mut a_r,
                ld_ar,
            )?;
            put_block(ad, ak1, lda_u, kb, k, &a_r);
            sygs2_slices(itype, false, kb, ad, akk, lda_u, bd, bkk, ldb_u, herm);
        }
        k += nbu;
    }
    Ok(())
}
