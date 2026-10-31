//! Componentwise absolute matrix-vector products: `la_geamv`, `la_gbamv`, `la_syamv`, `la_heamv`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes `y := alpha*abs(A)*abs(x) + beta*abs(y)` for a general, general
//! band, symmetric or Hermitian matrix `A`, as used by the extra-precise
//! iterative refinement drivers. Entries that are not symbolically zero are
//! pushed away from zero by `(n + 1) * safmin`.
//!
//! # Arguments
//! - `trans`, `uplo`, `m`, `n`, `kl`, `ku`, `a`/`ab`, `lda`: The matrix.
//! - `alpha`, `x`, `incx`, `beta`, `y`, `incy`: The vectors and scalars; `y`
//!   is real for every precision and `abs` is `|re| + |im|` for complex.
//!
//! # Errors
//! The dimension and increment arguments at the reference positions.
//!
//! # Notes
//! For a general band matrix with a stride other than one in `x` the
//! reference starts reading `x` from its first element for every row, not
//! from the first column of the band; this is reproduced.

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

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::options::{Trans, Uplo};

/// Fortran `SIGN(a, b)`.
fn fsign<R: RealScalar>(a: R, b: R) -> R {
    a.abs().copysign(b)
}

/// Shared head of one row/column of the product: the initial `y` entry and
/// whether the result is symbolically zero so far.
fn start<R: RealScalar>(beta: R, y: &mut R) -> bool {
    let zero = R::zero();
    if beta == zero {
        *y = zero;
        true
    } else if *y == zero {
        true
    } else {
        *y = beta * (*y).abs();
        false
    }
}

/// One accumulation step.
fn step<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    alpha: R,
    x: T,
    temp: R,
    symb_zero: &mut bool,
    y: &mut R,
) {
    let zero = R::zero();
    *symb_zero = *symb_zero && (x == T::zero() || temp == zero);
    *y = *y + alpha * x.abs1() * temp;
}

fn finish<R: RealScalar>(symb_zero: bool, safe1: R, y: &mut R) {
    if !symb_zero {
        *y = *y + fsign(safe1, *y);
    }
}

macro_rules! amv_wrappers {
    ($(#[$doc:meta])* $geamv:ident, $gbamv:ident, $syamv:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $geamv(
            trans: Trans, m: i32, n: i32, alpha: $r, a: &FortranArray<$t>, lda: i32, x: &FortranArray<$t>,
            incx: i32, beta: $r, y: &mut FortranArray<$r>, incy: i32,
        ) -> Result<()> {
            if m < 0 {
                return Err(LapackError::invalid_argument(2, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if lda < 1.max(m) {
                return Err(LapackError::invalid_argument(6, "LDA must be at least max(1, M)"));
            } else if incx == 0 {
                return Err(LapackError::invalid_argument(8, "INCX must not be zero"));
            } else if incy == 0 {
                return Err(LapackError::invalid_argument(11, "INCY must not be zero"));
            }
            band::<$t, $r>(
                false, trans, m, n, 0, 0, alpha, a.get_data(), lda as usize, x.get_data(), incx, beta,
                y.get_data_mut(), incy,
            );
            Ok(())
        }

        /// Band variant of the absolute matrix-vector product.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $gbamv(
            trans: Trans, m: i32, n: i32, kl: i32, ku: i32, alpha: $r, ab: &FortranArray<$t>, ldab: i32,
            x: &FortranArray<$t>, incx: i32, beta: $r, y: &mut FortranArray<$r>, incy: i32,
        ) -> Result<()> {
            if m < 0 {
                return Err(LapackError::invalid_argument(2, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if kl < 0 || kl > m - 1 {
                return Err(LapackError::invalid_argument(4, "KL must satisfy 0 <= KL <= M-1"));
            } else if ku < 0 || ku > n - 1 {
                return Err(LapackError::invalid_argument(5, "KU must satisfy 0 <= KU <= N-1"));
            } else if ldab < kl + ku + 1 {
                return Err(LapackError::invalid_argument(6, "LDAB must be at least KL + KU + 1"));
            } else if incx == 0 {
                return Err(LapackError::invalid_argument(8, "INCX must not be zero"));
            } else if incy == 0 {
                return Err(LapackError::invalid_argument(11, "INCY must not be zero"));
            }
            band::<$t, $r>(
                true, trans, m, n, kl, ku, alpha, ab.get_data(), ldab as usize, x.get_data(), incx, beta,
                y.get_data_mut(), incy,
            );
            Ok(())
        }

        /// Symmetric (Hermitian) variant of the absolute matrix-vector product.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $syamv(
            uplo: Uplo, n: i32, alpha: $r, a: &FortranArray<$t>, lda: i32, x: &FortranArray<$t>, incx: i32,
            beta: $r, y: &mut FortranArray<$r>, incy: i32,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if incx == 0 {
                return Err(LapackError::invalid_argument(7, "INCX must not be zero"));
            } else if incy == 0 {
                return Err(LapackError::invalid_argument(10, "INCY must not be zero"));
            }
            symmetric::<$t, $r>(
                uplo, n, alpha, a.get_data(), lda as usize, x.get_data(), incx, beta, y.get_data_mut(), incy,
            );
            Ok(())
        }
    };
}

amv_wrappers!(
    /// Real Single Precision implementation of `la_geamv`
    sla_geamv,
    sla_gbamv,
    sla_syamv,
    f32,
    f32
);
amv_wrappers!(
    /// Real Double Precision implementation of `la_geamv`
    dla_geamv,
    dla_gbamv,
    dla_syamv,
    f64,
    f64
);
amv_wrappers!(
    /// Complex Single Precision implementation of `la_geamv`
    cla_geamv,
    cla_gbamv,
    cla_syamv,
    Complex<f32>,
    f32
);
amv_wrappers!(
    /// Complex Double Precision implementation of `la_geamv`
    zla_geamv,
    zla_gbamv,
    zla_syamv,
    Complex<f64>,
    f64
);

/// Complex Single Precision implementation of `la_heamv`
///
/// # Errors
///
/// See the module docs.
pub fn cla_heamv(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    a: &FortranArray<Complex<f32>>,
    lda: i32,
    x: &FortranArray<Complex<f32>>,
    incx: i32,
    beta: f32,
    y: &mut FortranArray<f32>,
    incy: i32,
) -> Result<()> {
    cla_syamv(uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Double Precision implementation of `la_heamv`
///
/// # Errors
///
/// See the module docs.
pub fn zla_heamv(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    a: &FortranArray<Complex<f64>>,
    lda: i32,
    x: &FortranArray<Complex<f64>>,
    incx: i32,
    beta: f64,
    y: &mut FortranArray<f64>,
    incy: i32,
) -> Result<()> {
    zla_syamv(uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// `la_geamv` (`banded == false`, `kl = ku = 0` unused) and `la_gbamv`.
fn band<T: Scalar<Real = R> + Number, R: RealScalar + Number + Ops>(
    banded: bool,
    trans: Trans,
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    alpha: R,
    a: &[T],
    lda: usize,
    x: &[T],
    incx: i32,
    beta: R,
    y: &mut [R],
    incy: i32,
) {
    let (zero, one) = (R::zero(), R::one());
    if m == 0 || n == 0 || (alpha == zero && beta == one) {
        return;
    }
    let notrans = trans == Trans::NoTranspose;
    let (lenx, leny) = if notrans { (n, m) } else { (m, n) };
    let kx = if incx > 0 { 1 } else { 1 - (lenx - 1) * incx };
    let ky = if incy > 0 { 1 } else { 1 - (leny - 1) * incy };
    let safe1 = R::from(n + 1).expect("n") * R::safe_min();
    let (kd, ke) = (ku + 1, kl + 1);
    // 0-based position of the matrix entry that pairs row/column `i` with `j`
    let at = |i: i32, j: i32| -> usize {
        let (row, col) = if notrans { (i, j) } else { (j, i) };
        if banded {
            // AB(KD+I-J, J) for the no-transpose form, AB(KE-I+J, I) otherwise
            if notrans {
                ((kd + i - j - 1) as usize) + (j as usize - 1) * lda
            } else {
                ((ke - i + j - 1) as usize) + (i as usize - 1) * lda
            }
        } else {
            (row as usize - 1) + (col as usize - 1) * lda
        }
    };
    let mut iy = ky;
    for i in 1..=leny {
        let yi = &mut y[iy as usize - 1];
        let mut symb_zero = start(beta, yi);
        if alpha != zero {
            let (jlo, jhi) = if banded {
                ((i - kl).max(1), (i + ku).min(lenx))
            } else {
                (1, lenx)
            };
            if incx == 1 {
                for j in jlo..=jhi {
                    let temp = a[at(i, j)].abs1();
                    step(alpha, x[j as usize - 1], temp, &mut symb_zero, yi);
                }
            } else {
                // the reference restarts at the first element of `x` for every row
                let mut jx = kx;
                for j in jlo..=jhi {
                    let temp = a[at(i, j)].abs1();
                    step(alpha, x[jx as usize - 1], temp, &mut symb_zero, yi);
                    jx += incx;
                }
            }
        }
        finish(symb_zero, safe1, yi);
        iy += incy;
    }
}

/// `la_syamv` and `la_heamv`.
fn symmetric<T: Scalar<Real = R> + Number, R: RealScalar + Number + Ops>(
    uplo: Uplo,
    n: i32,
    alpha: R,
    a: &[T],
    lda: usize,
    x: &[T],
    incx: i32,
    beta: R,
    y: &mut [R],
    incy: i32,
) {
    let (zero, one) = (R::zero(), R::one());
    if n == 0 || (alpha == zero && beta == one) {
        return;
    }
    let kx = if incx > 0 { 1 } else { 1 - (n - 1) * incx };
    let ky = if incy > 0 { 1 } else { 1 - (n - 1) * incy };
    let safe1 = R::from(n + 1).expect("n") * R::safe_min();
    let upper = uplo == Uplo::Upper;
    let el = |r: i32, c: i32| a[(r as usize - 1) + (c as usize - 1) * lda].abs1();
    let mut iy = ky;
    for i in 1..=n {
        let yi = &mut y[iy as usize - 1];
        let mut symb_zero = start(beta, yi);
        if alpha != zero {
            let mut jx = kx;
            for j in 1..=n {
                // the stored triangle holds the entry of the pair (i, j)
                let temp = if (j <= i) == upper {
                    el(j, i)
                } else {
                    el(i, j)
                };
                let xv = if incx == 1 {
                    x[j as usize - 1]
                } else {
                    x[jx as usize - 1]
                };
                step(alpha, xv, temp, &mut symb_zero, yi);
                jx += incx;
            }
        }
        finish(symb_zero, safe1, yi);
        iy += incy;
    }
}
