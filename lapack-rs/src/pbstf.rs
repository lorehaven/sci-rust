//! Split Cholesky factorization of a positive definite band matrix: `pbstf`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes a split Cholesky factorization of a real symmetric (complex
//! Hermitian) positive definite band matrix `A`: `A = Sᴴ·S`, where `S` has
//! the same bandwidth as `A` and is "split": the leading `m = (n+kd)/2`
//! rows come from a standard factorization of the trailing block and the rest
//! from the reverse one. It is the factorization `sbgst` needs.
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `ab`, `ldab`: The band triangle; overwritten by `S`.
//!
//! # Errors
//! Validates `n` (2), `kd` (3) and `ldab` (5).
//!
//! # Returns
//! `Ok(0)`, or `Ok(j)` if the leading minor of order `j` is not positive
//! definite.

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
    clippy::int_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    clippy::missing_panics_doc,
    clippy::manual_midpoint,
    clippy::option_as_ref_deref
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::syr::syr;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vget;
use crate::options::Uplo;

type Fa<T> = FortranArray<T>;

macro_rules! pbstf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32) -> Result<i32> {
            pbstf($herm, uplo, n, kd, ab, ldab)
        }
    };
}

pbstf_wrapper!(
    /// Real Single Precision implementation of `pbstf`
    spbstf,
    f32,
    false
);
pbstf_wrapper!(
    /// Real Double Precision implementation of `pbstf`
    dpbstf,
    f64,
    false
);
pbstf_wrapper!(
    /// Complex Single Precision implementation of `pbstf`
    cpbstf,
    Complex<f32>,
    true
);
pbstf_wrapper!(
    /// Complex Double Precision implementation of `pbstf`
    zpbstf,
    Complex<f64>,
    true
);

fn pbstf<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    herm: bool,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<T>,
    ldab: i32,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(3, "KD must be non-negative"));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            5,
            "LDAB must be at least KD + 1",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let upper = uplo == Uplo::Upper;
    let kld = 1.max(ldab - 1) as usize;
    let ldu = ldab as usize;
    let m = (n + kd) / 2;
    let (zero, one) = (R::zero(), R::one());
    let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldu;
    let a = ab.get_data_mut();
    let alpha = T::from_real(-one);
    // x := x / ajj on a strided vector
    let scal = |a: &mut [T], len: i32, s: R, off: usize, inc: usize| {
        for k in 0..len as usize {
            a[off + k * inc] = a[off + k * inc].scale_real(s);
        }
    };
    let lacgv = |a: &mut [T], len: i32, off: usize, inc: usize| {
        if herm {
            for k in 0..len as usize {
                a[off + k * inc] = a[off + k * inc].conjugate();
            }
        }
    };
    // A := A - x*x^H on the triangle of order km whose (1,1) element is at `aoff`
    // and whose leading dimension is `kld`
    let rank1 = |a: &mut [T], km: i32, xoff: usize, xinc: usize, aoff: usize| {
        if km <= 0 {
            return;
        }
        let k = km as usize;
        let x = vget(a, xoff, xinc, k);
        let mut vals = vec![T::zero(); k * k];
        for c in 0..k {
            let (lo, hi) = if upper { (0, c + 1) } else { (c, k) };
            for r in lo..hi {
                vals[r + c * k] = a[aoff + r + c * kld];
            }
        }
        let mut w = FortranArray::new(&vals, &[k, k]);
        let _ = syr(herm, uplo, km, alpha, &x, 1, &mut w, km);
        for c in 0..k {
            let (lo, hi) = if upper { (0, c + 1) } else { (c, k) };
            for r in lo..hi {
                a[aoff + r + c * kld] = w.get_data()[r + c * k];
            }
        }
    };
    let diag_row = if upper { kd + 1 } else { 1 };
    // the standard-direction sweep from j = n down to m + 1
    let mut j = n;
    while j >= m + 1 {
        let mut ajj = a[ia(diag_row, j)].real_part();
        if ajj <= zero {
            if herm {
                a[ia(diag_row, j)] = T::from_real(ajj);
            }
            return Ok(j);
        }
        ajj = ajj.sqrt();
        a[ia(diag_row, j)] = T::from_real(ajj);
        let km = (j - 1).min(kd);
        if upper {
            scal(a, km, one / ajj, ia(kd + 1 - km, j), 1);
            rank1(a, km, ia(kd + 1 - km, j), 1, ia(kd + 1, j - km));
        } else {
            scal(a, km, one / ajj, ia(km + 1, j - km), kld);
            lacgv(a, km, ia(km + 1, j - km), kld);
            rank1(a, km, ia(km + 1, j - km), kld, ia(1, j - km));
            lacgv(a, km, ia(km + 1, j - km), kld);
        }
        j -= 1;
    }
    for j in 1..=m {
        let mut ajj = a[ia(diag_row, j)].real_part();
        if ajj <= zero {
            if herm {
                a[ia(diag_row, j)] = T::from_real(ajj);
            }
            return Ok(j);
        }
        ajj = ajj.sqrt();
        a[ia(diag_row, j)] = T::from_real(ajj);
        let km = kd.min(m - j);
        if km > 0 {
            if upper {
                scal(a, km, one / ajj, ia(kd, j + 1), kld);
                lacgv(a, km, ia(kd, j + 1), kld);
                rank1(a, km, ia(kd, j + 1), kld, ia(kd + 1, j + 1));
                lacgv(a, km, ia(kd, j + 1), kld);
            } else {
                scal(a, km, one / ajj, ia(2, j), 1);
                rank1(a, km, ia(2, j), 1, ia(1, j + 1));
            }
        }
    }
    Ok(0)
}
