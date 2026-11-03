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

macro_rules! larfy_wrapper {
    ($(#[$doc:meta])* $name:ident, $shim:ident, $t:ty, $symv:ident, $dot:ident, $axpy:ident, $syr2:ident) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            uplo: Uplo,
            n: i32,
            v: &impl AsMat<$t>,
            incv: i32,
            tau: $t,
            c: &mut impl AsMatMut<$t>,
            ldc: i32,
            work: &mut impl AsMatMut<$t>,
        ) {
            $shim(uplo, n, &v.as_mat(), incv, tau, &mut c.as_mat_mut(), ldc, &mut work.as_mat_mut());
        }

        /// The same on views, as a plain function (for kits that hold function pointers).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $shim(
            uplo: Uplo,
            n: i32,
            v: &MatRef<'_, $t>,
            incv: i32,
            tau: $t,
            c: &mut MatMut<'_, $t>,
            ldc: i32,
            work: &mut MatMut<'_, $t>,
        ) {
            larfy(
                uplo,
                n,
                v,
                incv,
                tau,
                c,
                ldc,
                work,
                |u, n, al, a, lda, x, incx, be, y, incy| $symv(u, n, al, a, lda, x, incx, be, y, incy),
                |n, x, incx, y, incy| $dot(n, x, incx, y, incy),
                |n, al, x, incx, y, incy| $axpy(n, al, x, incx, y, incy),
                |u, n, al, x, incx, y, incy, a, lda| $syr2(u, n, al, x, incx, y, incy, a, lda),
            );
        }
    };
}

larfy_wrapper!(
    /// Real Single Precision implementation of `larfy`
    slarfy,
    slarfy_m,
    f32,
    ssymv,
    sdot,
    saxpy,
    ssyr2
);
larfy_wrapper!(
    /// Real Double Precision implementation of `larfy`
    dlarfy,
    dlarfy_m,
    f64,
    dsymv,
    ddot,
    daxpy,
    dsyr2
);
larfy_wrapper!(
    /// Complex Single Precision implementation of `larfy`
    clarfy,
    clarfy_m,
    num_core::complex::Complex<f32>,
    chemv,
    cdotc,
    caxpy,
    cher2
);
larfy_wrapper!(
    /// Complex Double Precision implementation of `larfy`
    zlarfy,
    zlarfy_m,
    num_core::complex::Complex<f64>,
    zhemv,
    zdotc,
    zaxpy,
    zher2
);

#[allow(clippy::too_many_arguments)]
fn larfy<N: Number + Scalar + std::ops::Neg<Output = N>>(
    uplo: Uplo,
    n: i32,
    v: &MatRef<'_, N>,
    incv: i32,
    tau: N,
    c: &mut MatMut<'_, N>,
    ldc: i32,
    work: &mut MatMut<'_, N>,
    symv: impl Fn(
        Uplo,
        i32,
        N,
        &MatMut<'_, N>,
        i32,
        &MatRef<'_, N>,
        i32,
        N,
        &mut MatMut<'_, N>,
        i32,
    ) -> crate::error::Result<()>,
    dot: impl Fn(i32, &MatMut<'_, N>, i32, &MatRef<'_, N>, i32) -> N,
    axpy: impl Fn(i32, N, &MatRef<'_, N>, i32, &mut MatMut<'_, N>, i32),
    syr2: impl Fn(
        Uplo,
        i32,
        N,
        &MatRef<'_, N>,
        i32,
        &MatMut<'_, N>,
        i32,
        &mut MatMut<'_, N>,
        i32,
    ) -> crate::error::Result<()>,
) {
    if tau == N::zero() {
        return;
    }
    let one = N::one();
    let zero = N::zero();
    let real_one = <N::Real as num_core::traits::One>::one();
    let half = N::from_real(real_one / (real_one + real_one));

    // w := C*v.
    symv(uplo, n, one, &*c, ldc, v, incv, zero, work, 1)
        .expect("n, ldc and the given increments are always consistent");

    // w := w - (tau/2)*(vᴴ*w)*v.
    let alpha = -(half * tau * dot(n, &*work, 1, v, incv));
    axpy(n, alpha, v, incv, work, 1);

    // C := C - tau*v*wᴴ - conj(tau)*w*vᴴ.
    syr2(uplo, n, -tau, v, incv, &*work, 1, c, ldc)
        .expect("n, ldc and the given increments are always consistent");
}
