//! Multiplies a complex matrix by a square real matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lacrm` performs the simple matrix-matrix product `C := A * B`, where
//! `A` (`m` by `n`) and `C` (`m` by `n`) are complex but `B` (`n` by `n`)
//! is real. Since `B` has zero imaginary part throughout,
//! `Re(C) = Re(A)*B` and `Im(C) = Im(A)*B` independently - no cross terms
//! - so the reference computes each with its own real `*gemm` call rather
//! than a full complex multiply.
//!
//! # Arguments
//! - `m`: The number of rows of `A` and `C`. `m >= 0`.
//! - `n`: The order of `B` and the number of columns of `A`/`C`. `n >= 0`.
//! - `a`: The `m` by `n` complex matrix `A`.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `b`: The `n` by `n` real matrix `B`.
//! - `ldb`: Leading dimension of `B`, forwarded to the underlying `gemm`
//!   call unchanged.
//! - `c`: On exit, the `m` by `n` product `A * B`.
//! - `ldc`: Leading dimension of `C`; same convention as `lda`.
//! - `rwork`: Real scratch space, dimension `2*m*n`, matching the
//!   reference's own workspace requirement. The reference splits it into
//!   two `m`-by-`n` halves and round-trips both `gemm` calls' input *and*
//!   output through them; since nothing downstream of this routine ever
//!   reads `rwork` back (it exists only because the reference's `DGEMM`
//!   needs a `FortranArray`-shaped operand, which here is instead a
//!   freshly built one), this port only uses it for the extracted
//!   real/imaginary part of `A` that feeds each `gemm` call, not as a
//!   round-trip buffer for the result too.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::blas::gemm::{dgemm, sgemm};
use crate::options::Trans;

/// Complex Single Precision implementation of `lacrm`
#[allow(clippy::too_many_arguments)]
pub fn clacrm(
    m: i32,
    n: i32,
    a: &FortranArray<Complex<f32>>,
    _lda: i32,
    b: &FortranArray<f32>,
    ldb: i32,
    c: &mut FortranArray<Complex<f32>>,
    _ldc: i32,
    rwork: &mut FortranArray<f32>,
) {
    lacrm(m, n, a, b, ldb, c, rwork, sgemm);
}

/// Complex Double Precision implementation of `lacrm`
#[allow(clippy::too_many_arguments)]
pub fn zlacrm(
    m: i32,
    n: i32,
    a: &FortranArray<Complex<f64>>,
    _lda: i32,
    b: &FortranArray<f64>,
    ldb: i32,
    c: &mut FortranArray<Complex<f64>>,
    _ldc: i32,
    rwork: &mut FortranArray<f64>,
) {
    lacrm(m, n, a, b, ldb, c, rwork, dgemm);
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
fn lacrm<R: num::traits::Float + Number>(
    m: i32,
    n: i32,
    a: &FortranArray<Complex<R>>,
    b: &FortranArray<R>,
    ldb: i32,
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
                rwork[(j - 1) * m + i] = extract(a[(i, j)]);
            }
        }
        let part_a = FortranArray::new(&rwork.get_data()[..mu * nu], &[mu, nu]);
        let mut out = FortranArray::new(&vec![zero; mu * nu], &[mu, nu]);
        gemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            one,
            &part_a,
            m,
            b,
            ldb,
            zero,
            &mut out,
            m,
        )
        .expect("m, n, ldb and the freshly built m-by-n operands are always consistent");

        let out_data = out.get_data();
        for j in 1..=n {
            for i in 1..=m {
                let v = out_data[usize::try_from((j - 1) * m + (i - 1)).unwrap_or(0)];
                c[(i, j)] = combine(v, c[(i, j)]);
            }
        }
    };

    // Re(C) = Re(A) * B.
    multiply_part(|z| z.re, |v, old| Complex::new(v, old.im));
    // Im(C) = Im(A) * B.
    multiply_part(|z| z.im, |v, old| Complex::new(old.re, v));
}
