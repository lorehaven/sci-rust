//! Multiplies a square real matrix by a complex matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larcm` performs the simple matrix-matrix product `C := A * B`, where `A`
//! (`m` by `m`) is real, `B` (`m` by `n`) and `C` (`m` by `n`) are complex.
//! Since `A` has zero imaginary part throughout,
//! `Re(C) = A*Re(B)` and `Im(C) = A*Im(B)` independently - no cross terms -
//! so the reference computes each with its own real `*gemm` call rather than
//! a full complex multiply. It is the mirror image of [`crate::lacrm`].
//!
//! # Arguments
//! - `m`: The number of rows and columns of `A` and rows of `B`, `C`.
//!   `m >= 0`.
//! - `n`: The number of columns of `B` and `C`. `n >= 0`.
//! - `a`: The `m` by `m` real matrix `A`.
//! - `lda`: Leading dimension of `A`, forwarded to the underlying `gemm`.
//! - `b`: The `m` by `n` complex matrix `B`.
//! - `ldb`: Leading dimension of `B`; carried by the array's shape and kept
//!   in the signature to mirror the reference.
//! - `c`: On exit, the `m` by `n` product `A * B`.
//! - `ldc`: Leading dimension of `C`; same convention as `ldb`.
//! - `rwork`: Real scratch space, dimension `2*m*n`. As in the reference it
//!   is split into two `m`-by-`n` halves: the real (then imaginary) part of
//!   `B` is staged in the first, and each `gemm` product is left in the
//!   second, so on exit the halves hold `Im(B)` and `A * Im(B)`.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::{dgemm, sgemm};
use crate::options::Trans;

/// Complex Single Precision implementation of `larcm`
#[allow(clippy::too_many_arguments)]
pub fn clarcm(
    m: i32,
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    b: &FortranArray<Complex<f32>>,
    _ldb: i32,
    c: &mut FortranArray<Complex<f32>>,
    _ldc: i32,
    rwork: &mut FortranArray<f32>,
) {
    larcm(m, n, a, lda, b, c, rwork, sgemm);
}

/// Complex Double Precision implementation of `larcm`
#[allow(clippy::too_many_arguments)]
pub fn zlarcm(
    m: i32,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    b: &FortranArray<Complex<f64>>,
    _ldb: i32,
    c: &mut FortranArray<Complex<f64>>,
    _ldc: i32,
    rwork: &mut FortranArray<f64>,
) {
    larcm(m, n, a, lda, b, c, rwork, dgemm);
}

type GemmFn<R> = fn(
    Trans,
    Trans,
    i32,
    i32,
    i32,
    R,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    R,
    &mut FortranArray<R>,
    i32,
) -> crate::error::Result<()>;

#[allow(clippy::too_many_arguments)]
fn larcm<R: num_core::traits::Float + Number>(
    m: i32,
    n: i32,
    a: &FortranArray<R>,
    lda: i32,
    b: &FortranArray<Complex<R>>,
    c: &mut FortranArray<Complex<R>>,
    rwork: &mut FortranArray<R>,
    gemm: GemmFn<R>,
) {
    if m == 0 || n == 0 {
        return;
    }

    let one = R::one();
    let zero = R::zero();
    let mu = usize::try_from(m).unwrap_or(0);
    let nu = usize::try_from(n).unwrap_or(0);

    let mut multiply_part = |extract: fn(Complex<R>) -> R,
                             combine: fn(R, Complex<R>) -> Complex<R>| {
        for j in 1..=n {
            for i in 1..=m {
                rwork[(j - 1) * m + i] = extract(b[(i, j)]);
            }
        }
        let part_b = FortranArray::new(&rwork.get_data()[..mu * nu], &[mu, nu]);
        let mut out = FortranArray::new(&vec![zero; mu * nu], &[mu, nu]);
        gemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            one,
            a,
            lda,
            &part_b,
            m,
            zero,
            &mut out,
            m,
        )
        .expect("m, n, lda and the freshly built m-by-n operands are always consistent");

        let out_data = out.get_data();
        // The reference leaves each product in the second half of `rwork`.
        rwork.get_data_mut()[mu * nu..mu * nu * 2].copy_from_slice(out_data);
        for j in 1..=n {
            for i in 1..=m {
                let v = out_data[usize::try_from((j - 1) * m + (i - 1)).unwrap_or(0)];
                c[(i, j)] = combine(v, c[(i, j)]);
            }
        }
    };

    // Re(C) = A * Re(B).
    multiply_part(|z| z.re, |v, old| Complex::new(v, old.im));
    // Im(C) = A * Im(B).
    multiply_part(|z| z.im, |v, old| Complex::new(old.re, v));
}
