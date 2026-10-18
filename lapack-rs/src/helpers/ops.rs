//! Thin wrappers that select the real (`syrk`, `syr2k`, `symm`) or the
//! complex Hermitian (`herk`, `her2k`, `hemm`) BLAS kernel from a flag, so
//! routines shared between the real and complex references can be written
//! once.

#![allow(clippy::redundant_pub_crate, clippy::too_many_arguments)]

use fortran_array::prelude::*;

use crate::blas::herk::herk;
use crate::blas::syr2k::{her2k, syr2k};
use crate::blas::syrk::syrk;
use crate::error::Result;

/// `C := alpha*A*Aᴴ + beta*C` (`herk`) or `C := alpha*A*Aᵀ + beta*C` (`syrk`).
pub(crate) fn rk<T: Scalar + Number>(
    herm: bool,
    nota: bool,
    upper: bool,
    n: i32,
    k: i32,
    alpha: T::Real,
    a: &FortranArray<T>,
    lda: i32,
    beta: T::Real,
    c: &mut FortranArray<T>,
    ldc: i32,
) -> Result<()> {
    if herm {
        herk(nota, upper, n, k, alpha, a, lda, beta, c, ldc)
    } else {
        syrk(
            nota,
            upper,
            n,
            k,
            T::from_real(alpha),
            a,
            lda,
            T::from_real(beta),
            c,
            ldc,
        )
    }
}

/// `her2k` (complex) or `syr2k` (real), with a real `beta`.
pub(crate) fn r2k<T: Scalar + Number>(
    herm: bool,
    nota: bool,
    upper: bool,
    n: i32,
    k: i32,
    alpha: T,
    a: &FortranArray<T>,
    lda: i32,
    b: &FortranArray<T>,
    ldb: i32,
    beta: T::Real,
    c: &mut FortranArray<T>,
    ldc: i32,
) -> Result<()> {
    if herm {
        her2k(nota, upper, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    } else {
        syr2k(
            nota,
            upper,
            n,
            k,
            alpha,
            a,
            lda,
            b,
            ldb,
            T::from_real(beta),
            c,
            ldc,
        )
    }
}
