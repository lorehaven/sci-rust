//! Solves `A*X = scale*RHS` using the LU factorization with complete
//! pivoting computed by [`crate::getc2`].
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gesc2` solves the `n`-by-`n` system `A*X = scale*RHS`, given the
//! `L`/`U`/pivot factors [`crate::getc2`] already produced (`A = P*L*U*Q`).
//! `scale`, `0 <= scale <= 1`, is chosen to keep the solution from
//! overflowing.
//!
//! # Arguments
//! - `n`: The order of `A`.
//! - `a`: The `L`/`U` factors from [`crate::getc2`].
//! - `lda`: Leading dimension of `A`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `rhs`: On entry, the right-hand side `b` (length `n`). On exit, the
//!   solution `x`.
//! - `ipiv`, `jpiv`: The row/column pivots [`crate::getc2`] produced.
//!
//! # Returns
//! `scale`, `0 <= scale <= 1`.
//!
//! # Note
//! The reference computes a `BIGNUM = ONE/SMLNUM` that, as in
//! [`crate::getc2`], is never referenced again - not reproduced here. The
//! complex form's `TEMP = DCMPLX(ONE/TWO, ZERO) / ABS(RHS(I))` divides a
//! real-valued complex number by another real-valued complex number,
//! which [`Scalar::fortran_div`]'s Smith's-algorithm rounding reduces to
//! plain real division exactly (no complex cross-terms survive when both
//! operands have zero imaginary part) - so it's computed as the
//! equivalent real division directly, then lifted with
//! [`Scalar::from_real`], rather than routed through a division that
//! would be complex only in name. The other division,
//! `TEMP = DCMPLX(ONE,ZERO)/A(I,I)`, is a genuine complex reciprocal and
//! does go through [`Scalar::fortran_div`]. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of `gesc2`
#[must_use]
pub fn sgesc2(
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    rhs: &mut FortranArray<f32>,
    ipiv: &FortranArray<i32>,
    jpiv: &FortranArray<i32>,
) -> f32 {
    let eps = crate::lamch::slamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    gesc2(
        n,
        a,
        lda,
        rhs,
        ipiv,
        jpiv,
        eps,
        safmin,
        crate::blas::iamax::isamax,
        crate::blas::scal::sscal,
        crate::laswp::slaswp,
    )
}

/// Real Double Precision implementation of `gesc2`
#[must_use]
pub fn dgesc2(
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    rhs: &mut FortranArray<f64>,
    ipiv: &FortranArray<i32>,
    jpiv: &FortranArray<i32>,
) -> f64 {
    let eps = crate::lamch::dlamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    gesc2(
        n,
        a,
        lda,
        rhs,
        ipiv,
        jpiv,
        eps,
        safmin,
        crate::blas::iamax::idamax,
        crate::blas::scal::dscal,
        crate::laswp::dlaswp,
    )
}

/// Complex Single Precision implementation of `gesc2`
#[must_use]
pub fn cgesc2(
    n: i32,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    rhs: &mut FortranArray<num_core::complex::Complex<f32>>,
    ipiv: &FortranArray<i32>,
    jpiv: &FortranArray<i32>,
) -> f32 {
    let eps = crate::lamch::slamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    gesc2(
        n,
        a,
        lda,
        rhs,
        ipiv,
        jpiv,
        eps,
        safmin,
        crate::blas::iamax::icamax,
        crate::blas::scal::cscal,
        crate::laswp::claswp,
    )
}

/// Complex Double Precision implementation of `gesc2`
#[must_use]
pub fn zgesc2(
    n: i32,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    rhs: &mut FortranArray<num_core::complex::Complex<f64>>,
    ipiv: &FortranArray<i32>,
    jpiv: &FortranArray<i32>,
) -> f64 {
    let eps = crate::lamch::dlamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    gesc2(
        n,
        a,
        lda,
        rhs,
        ipiv,
        jpiv,
        eps,
        safmin,
        crate::blas::iamax::izamax,
        crate::blas::scal::zscal,
        crate::laswp::zlaswp,
    )
}

/// `laswp`'s own signature (`n, a, lda, k1, k2, ipiv, incx`), named so the
/// injected function-pointer parameter below doesn't trip
/// `clippy::type_complexity`.
type LaswpFn<T> = fn(i32, &mut FortranArray<T>, i32, i32, i32, &FortranArray<i32>, i32);

#[allow(clippy::too_many_arguments)]
fn gesc2<T: Scalar<Real = R> + Number, R: RealScalar>(
    n: i32,
    a: &FortranArray<T>,
    lda: i32,
    rhs: &mut FortranArray<T>,
    ipiv: &FortranArray<i32>,
    jpiv: &FortranArray<i32>,
    eps: R,
    safmin: R,
    iamax: fn(i32, &FortranArray<T>, i32) -> i32,
    scal: fn(i32, T, &mut FortranArray<T>, i32),
    laswp: LaswpFn<T>,
) -> R {
    let one = R::one();
    let two = one + one;
    let smlnum = safmin / eps;

    // Apply the row permutation ipiv to rhs.
    laswp(1, rhs, lda, 1, n - 1, ipiv, 1);

    // Solve for the L part.
    let (nu, ld) = (
        n.max(0).unsigned_abs() as usize,
        lda.max(1).unsigned_abs() as usize,
    );
    {
        let ad = a.get_data();
        let r = rhs.get_data_mut();
        for i in 0..nu.saturating_sub(1) {
            let ri = r[i];
            let col = &ad[i * ld + i + 1..i * ld + nu];
            for (x, &l) in r[i + 1..nu].iter_mut().zip(col) {
                *x -= l * ri;
            }
        }
    }

    // Solve for the U part, scaling if necessary to avoid overflow.
    let mut scale = one;
    let imax = iamax(n, rhs, 1);
    let rhs_max_abs = rhs[imax].modulus();
    if two * smlnum * rhs_max_abs > a[(n, n)].modulus() {
        let temp_real = (one / two) / rhs_max_abs;
        scal(n, T::from_real(temp_real), rhs, 1);
        scale *= temp_real;
    }

    {
        let ad = a.get_data();
        let r = rhs.get_data_mut();
        for i in (0..nu).rev() {
            let temp = T::one().fortran_div(ad[i * ld + i]);
            let mut ri = r[i] * temp;
            for j in i + 1..nu {
                ri -= r[j] * (ad[j * ld + i] * temp);
            }
            r[i] = ri;
        }
    }

    // Apply the column permutation jpiv to the solution.
    laswp(1, rhs, lda, 1, n - 1, jpiv, -1);
    scale
}
