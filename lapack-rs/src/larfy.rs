//! Applies an elementary reflector to a symmetric or Hermitian matrix from
//! both sides.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larfy` applies the elementary reflector (Householder matrix)
//! `H = I - tau*v*vᴴ` to an `n`-by-`n` symmetric (real forms) or
//! Hermitian (complex forms) matrix `C`, from both the left and the
//! right: `C := H*C*H`. If `tau` is zero, `H` is the identity and `C` is
//! left unchanged.
//!
//! Used by this crate's/the reference's own test infrastructure to
//! generate matrices with known eigenvector structure, not by any other
//! computational routine.
//!
//! # Arguments
//! - `uplo`: Which triangle of `C` is stored - `Uplo::Upper` or
//!   `Uplo::Lower`. Only that triangle is read or written.
//! - `n`: The order of `C`. `n >= 0`.
//! - `v`: The reflector vector, length `1 + (n-1)*|incv|`.
//! - `incv`: The stride between successive elements of `v`. Must not be
//!   zero.
//! - `tau`: The reflector's scalar.
//! - `c`: The `n`-by-`n` matrix `C` (mutable), referenced only in the
//!   triangle `uplo` selects. On exit, overwritten by `H*C*H`.
//! - `ldc`: Leading dimension of `C`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `work`: Scratch space, length `n`.
//!
//! # Note
//! `C := H*C*H = C - tau*v*wᴴ - conj(tau)*w*vᴴ` where
//! `w := C*v - (tau/2)*(vᴴ*C*v)*v`, computed here exactly as the
//! reference computes it: a symmetric/Hermitian matrix-vector product
//! (`symv`/`hemv`), a dot product and `axpy` to fold in the `-tau/2`
//! correction, then a symmetric/Hermitian rank-2 update (`syr2`/`her2`)
//! - reusing this crate's existing BLAS Level 2 kernels for all four,
//! injected by precision the same way [`crate::getf2`] injects its
//! `iamax`. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::axpy::{caxpy, daxpy, saxpy, zaxpy};
use crate::blas::dot::{cdotc, ddot, sdot, zdotc};
use crate::blas::symv::{chemv, dsymv, ssymv, zhemv};
use crate::blas::syr2::{cher2, dsyr2, ssyr2, zher2};
use crate::options::Uplo;

/// Real Single Precision implementation of `larfy`
#[allow(clippy::too_many_arguments)]
pub fn slarfy(
    uplo: Uplo,
    n: i32,
    v: &FortranArray<f32>,
    incv: i32,
    tau: f32,
    c: &mut FortranArray<f32>,
    ldc: i32,
    work: &mut FortranArray<f32>,
) {
    larfy(
        uplo, n, v, incv, tau, c, ldc, work, ssymv, sdot, saxpy, ssyr2,
    );
}

/// Real Double Precision implementation of `larfy`
#[allow(clippy::too_many_arguments)]
pub fn dlarfy(
    uplo: Uplo,
    n: i32,
    v: &FortranArray<f64>,
    incv: i32,
    tau: f64,
    c: &mut FortranArray<f64>,
    ldc: i32,
    work: &mut FortranArray<f64>,
) {
    larfy(
        uplo, n, v, incv, tau, c, ldc, work, dsymv, ddot, daxpy, dsyr2,
    );
}

/// Complex Single Precision implementation of `larfy`
#[allow(clippy::too_many_arguments)]
pub fn clarfy(
    uplo: Uplo,
    n: i32,
    v: &FortranArray<num_core::complex::Complex<f32>>,
    incv: i32,
    tau: num_core::complex::Complex<f32>,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
) {
    larfy(
        uplo, n, v, incv, tau, c, ldc, work, chemv, cdotc, caxpy, cher2,
    );
}

/// Complex Double Precision implementation of `larfy`
#[allow(clippy::too_many_arguments)]
pub fn zlarfy(
    uplo: Uplo,
    n: i32,
    v: &FortranArray<num_core::complex::Complex<f64>>,
    incv: i32,
    tau: num_core::complex::Complex<f64>,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
) {
    larfy(
        uplo, n, v, incv, tau, c, ldc, work, zhemv, zdotc, zaxpy, zher2,
    );
}

type SymvFn<N> = fn(
    Uplo,
    i32,
    N,
    &FortranArray<N>,
    i32,
    &FortranArray<N>,
    i32,
    N,
    &mut FortranArray<N>,
    i32,
) -> crate::error::Result<()>;
type Syr2Fn<N> = fn(
    Uplo,
    i32,
    N,
    &FortranArray<N>,
    i32,
    &FortranArray<N>,
    i32,
    &mut FortranArray<N>,
    i32,
) -> crate::error::Result<()>;
type DotFn<N> = fn(i32, &FortranArray<N>, i32, &FortranArray<N>, i32) -> N;
type AxpyFn<N> = fn(i32, N, &FortranArray<N>, i32, &mut FortranArray<N>, i32);

#[allow(clippy::too_many_arguments)]
fn larfy<N: Number + Scalar + std::ops::Neg<Output = N>>(
    uplo: Uplo,
    n: i32,
    v: &FortranArray<N>,
    incv: i32,
    tau: N,
    c: &mut FortranArray<N>,
    ldc: i32,
    work: &mut FortranArray<N>,
    symv: SymvFn<N>,
    dot: DotFn<N>,
    axpy: AxpyFn<N>,
    syr2: Syr2Fn<N>,
) {
    if tau == N::zero() {
        return;
    }
    let one = N::one();
    let zero = N::zero();
    let real_one = <N::Real as num_core::traits::One>::one();
    let half = N::from_real(real_one / (real_one + real_one));

    // w := C*v.
    symv(uplo, n, one, c, ldc, v, incv, zero, work, 1)
        .expect("n, ldc and the given increments are always consistent");

    // w := w - (tau/2)*(vᴴ*w)*v.
    let alpha = -(half * tau * dot(n, work, 1, v, incv));
    axpy(n, alpha, v, incv, work, 1);

    // C := C - tau*v*wᴴ - conj(tau)*w*vᴴ.
    syr2(uplo, n, -tau, v, incv, work, 1, c, ldc)
        .expect("n, ldc and the given increments are always consistent");
}
