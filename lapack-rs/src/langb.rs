//! Norm of a general band matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `langb` returns the value of one of several norms of an `n` by `n`
//! general band matrix `A` with `kl` sub- and `ku` super-diagonals, stored
//! in banded form, selected by [`Norm`] — see [`crate::lange`], which this
//! specialises to banded storage.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `n`: The order of `A`. When `n = 0`, `langb` is zero.
//! - `kl`: The number of sub-diagonals, `kl >= 0`.
//! - `ku`: The number of super-diagonals, `ku >= 0`.
//! - `ab`: The band, `AB(ku+1+i-j, j) = A(i,j)` for `max(1,j-ku) <= i <=
//!   min(n,j+kl)`.
//! - `ldab`: Leading dimension of `ab`, `>= kl+ku+1`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! Unlike the symmetric band norms, `A` is not assumed symmetric, so there is
//! no diagonal special-casing anywhere: the Frobenius norm is one plain
//! [`crate::lassq`] call per column over its whole referenced band, and the
//! one-/infinity-norms are computed independently (they don't coincide).
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Norm;

/// Real Single Precision implementation of langb
#[must_use]
pub fn slangb(
    norm: Norm,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &FortranArray<f32>,
    ldab: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    langb(norm, n, kl, ku, ab, ldab, work, slassq)
}

/// Real Double Precision implementation of langb
#[must_use]
pub fn dlangb(
    norm: Norm,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &FortranArray<f64>,
    ldab: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    langb(norm, n, kl, ku, ab, ldab, work, dlassq)
}

/// Complex Single Precision implementation of langb
#[must_use]
pub fn clangb(
    norm: Norm,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &FortranArray<num_core::complex::Complex<f32>>,
    ldab: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    langb(norm, n, kl, ku, ab, ldab, work, classq)
}

/// Complex Double Precision implementation of langb
#[must_use]
pub fn zlangb(
    norm: Norm,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &FortranArray<num_core::complex::Complex<f64>>,
    ldab: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    langb(norm, n, kl, ku, ab, ldab, work, zlassq)
}

/// 0-based `(ab_row_start, orig_row_start, len)` of the referenced band in
/// column `j` (0-based): `ab_row_start` into the `(kl+ku+1)`-row storage,
/// `orig_row_start` into the `n`-row original matrix (and so into `work`),
/// both advancing together over `len` entries.
const fn band(n: usize, kl: usize, ku: usize, j: usize) -> (usize, usize, usize) {
    let orig_start = j.saturating_sub(ku);
    let orig_end = if j + kl < n - 1 { j + kl } else { n - 1 };
    let ab_start = ku.saturating_sub(j);
    (ab_start, orig_start, orig_end - orig_start + 1)
}

/// Generic kernel, shared by the real and complex forms. `lassq` is the
/// precision-specific scaled-sum-of-squares routine.
///
/// The `usize -> i32` cast below is lossless: `len` is bounded by `nu`,
/// which is `n.unsigned_abs()` of the original `i32 n`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn langb<T, R>(
    norm: Norm,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &FortranArray<T>,
    ldab: i32,
    work: &mut FortranArray<R>,
    lassq: fn(i32, &FortranArray<T>, i32, &mut R, &mut R),
) -> R
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let zero = R::zero();
    if n == 0 {
        return zero;
    }
    let nu = n.unsigned_abs() as usize;
    let klu = kl.unsigned_abs() as usize;
    let kuu = ku.unsigned_abs() as usize;
    let ldabu = ldab.unsigned_abs() as usize;
    let ab_data = ab.get_data();
    match norm {
        // max(abs(A(i,j))).
        Norm::Max => {
            let mut value = zero;
            for j in 0..nu {
                let (ab_start, _, len) = band(nu, klu, kuu, j);
                for &v in &ab_data[j * ldabu + ab_start..][..len] {
                    let sum = v.modulus();
                    if value < sum || sum.is_nan() {
                        value = sum;
                    }
                }
            }
            value
        }
        // Largest absolute column sum over the band.
        Norm::One => {
            let mut value = zero;
            for j in 0..nu {
                let (ab_start, _, len) = band(nu, klu, kuu, j);
                let mut sum = zero;
                for &v in &ab_data[j * ldabu + ab_start..][..len] {
                    sum += v.modulus();
                }
                if value < sum || sum.is_nan() {
                    value = sum;
                }
            }
            value
        }
        // Largest absolute row sum, accumulated in `work`.
        Norm::Inf => {
            let work_slice = &mut work.get_data_mut()[..nu];
            for wi in work_slice.iter_mut() {
                *wi = zero;
            }
            for j in 0..nu {
                let (ab_start, orig_start, len) = band(nu, klu, kuu, j);
                for (wi, &v) in work_slice[orig_start..][..len]
                    .iter_mut()
                    .zip(&ab_data[j * ldabu + ab_start..][..len])
                {
                    *wi += v.modulus();
                }
            }
            let mut value = zero;
            for &sum in work_slice.iter() {
                if value < sum || sum.is_nan() {
                    value = sum;
                }
            }
            value
        }
        // sqrt(sum |a_ij|^2), one `lassq` call per column over its band.
        Norm::Frobenius => {
            let mut scale = zero;
            let mut sum = R::one();
            for j in 0..nu {
                let (ab_start, _, len) = band(nu, klu, kuu, j);
                let col = FortranArray::new(&ab_data[j * ldabu + ab_start..][..len], &[len]);
                lassq(len as i32, &col, 1, &mut scale, &mut sum);
            }
            scale * sum.sqrt()
        }
    }
}
