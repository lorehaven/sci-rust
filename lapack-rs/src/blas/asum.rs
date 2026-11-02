//! Sums the absolute values of the elements of a vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `asum` returns
//!
//! ```text
//! sum( |x(i)| )
//! ```
//!
//! For the complex variants each term is the `CABS1` magnitude
//! `|Re(x(i))| + |Im(x(i))|`, **not** the modulus, so the result is a real
//! number even for a complex input.
//!
//! # Arguments
//! - `n`: The number of elements in the vector `x`.
//! - `sx`: The vector `x`.
//! - `incx`: The stride between successive elements of `sx`. Must be `> 0`.
//!
//! # Note
//! Like `scal`, this routine treats a non-positive increment as a quick
//! return rather than as a backwards traversal.
//!
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

use num_core::traits::Zero;

/// Real Single Precision implementation of asum
#[must_use]
pub fn sasum(n: i32, sx: &impl AsMat<f32>, incx: i32) -> f32 {
    asum(n, sx, incx)
}

/// Real Double Precision implementation of asum
#[must_use]
pub fn dasum(n: i32, sx: &impl AsMat<f64>, incx: i32) -> f64 {
    asum(n, sx, incx)
}

/// Sums the `CABS1` magnitudes of a Complex Single Precision vector
///
/// Returns a real value: `sum( |Re| + |Im| )`.
#[must_use]
pub fn scasum(n: i32, cx: &impl AsMat<num_core::complex::Complex<f32>>, incx: i32) -> f32 {
    asum(n, cx, incx)
}

/// Sums the `CABS1` magnitudes of a Complex Double Precision vector
///
/// Returns a real value: `sum( |Re| + |Im| )`.
#[must_use]
pub fn dzasum(n: i32, cx: &impl AsMat<num_core::complex::Complex<f64>>, incx: i32) -> f64 {
    asum(n, cx, incx)
}

/// How one element folds into the running total.
///
/// This is not simply `acc + element.abs1()`, because the reference does not
/// use one form for all four variants and floating point addition is not
/// associative:
///
/// * `SCASUM` accumulates `(acc + |Re|) + |Im|` -- two separate additions;
/// * `DZASUM` calls `DCABS1`, so it accumulates `acc + (|Re| + |Im|)`.
///
/// Those round differently, and a bit-exact comparison against the reference
/// catches it. The asymmetry is in reference LAPACK, not an accident here.
trait AsumTerm: Scalar {
    /// Folds `self` into `acc` exactly as the corresponding reference routine
    /// does.
    fn accumulate(self, acc: Self::Real) -> Self::Real;
}

impl AsumTerm for f32 {
    fn accumulate(self, acc: Self::Real) -> Self::Real {
        acc + self.abs()
    }
}

impl AsumTerm for f64 {
    fn accumulate(self, acc: Self::Real) -> Self::Real {
        acc + self.abs()
    }
}

impl AsumTerm for num_core::complex::Complex<f32> {
    /// `SCASUM` inlines the magnitude as two additions.
    fn accumulate(self, acc: Self::Real) -> Self::Real {
        acc + self.re.abs() + self.im.abs()
    }
}

impl AsumTerm for num_core::complex::Complex<f64> {
    /// `DZASUM` goes through `DCABS1`, which sums the components first.
    fn accumulate(self, acc: Self::Real) -> Self::Real {
        acc + crate::blas::cabs1::dcabs1(self)
    }
}

/// The accumulator type is `N::Real`, not `N`: summing the magnitudes of a
/// complex vector produces a real number.
fn asum<N>(n: i32, sx: &impl AsMat<N>, incx: i32) -> N::Real
where
    N: Number + AsumTerm,
{
    let sx = &sx.as_mat();
    let mut stemp = N::Real::zero();
    if n <= 0 || incx <= 0 {
        return stemp;
    }

    // The reference unrolls the unit-stride loop six at a time, but it does so
    // by extending one accumulate expression:
    //   STEMP = STEMP + ABS(X(I)) + ABS(X(I+1)) + ...
    // which Fortran evaluates left to right. That is the same summation order
    // as accumulating one element at a time, so the total is bit-identical --
    // this matters here in a way it did not for scal/copy, because floating
    // point addition is not associative and a different grouping would give a
    // different answer.
    if incx == 1 {
        // Slice iteration keeps the reference's left-to-right accumulation order
        // (so the sum is bit-identical) while shedding the per-element indexing.
        let nu = n.unsigned_abs() as usize;
        for &v in &sx.get_data()[..nu] {
            stemp = v.accumulate(stemp);
        }
    } else {
        let mut i = 1;
        while i <= n * incx {
            stemp = sx[i].accumulate(stemp);
            i += incx;
        }
    }
    stemp
}
