//! Internal numeric helpers shared by the routine implementations.
//!
//! This module is **not** part of the public API: it is private to the crate
//! and nothing here is re-exported. It exists so that the routine modules can
//! share small primitives without those primitives becoming a published
//! interface this crate has to keep stable.
//!
//! Everything here has one purpose — **reproducing the semantics of the
//! reference Fortran implementation exactly, including its rounding**. The
//! obvious implementations available from `num-complex` are mathematically
//! correct but use different algorithms than the ones a Fortran compiler
//! emits, and the results differ in the last unit in the last place. Since
//! this crate is validated against reference LAPACK bit-for-bit, that
//! difference is the difference between a passing and a failing test.

/// Complex elementary operations matching the Fortran intrinsics.
pub mod complex_math;

/// Overflow-safe sum-of-squares accumulation, shared by nrm2 and lassq.
pub mod sum_squares;

/// Calls into the BLAS kernels on sub-blocks addressed by offset.
pub mod blocks;

/// Real/Hermitian-agnostic wrappers over the BLAS kernels that differ
/// between the real and complex reference routines.
pub mod ops;

pub(crate) mod jacobi;

pub(crate) mod jacobi_c;

pub(crate) mod qp3;

pub(crate) mod jsv;

pub(crate) mod lu;

pub mod cells;
pub(crate) mod packed;
pub(crate) mod rfpwin;
pub(crate) mod rfs;
pub mod seed;
pub(crate) mod win;

/// Stores the integer `v` in `WORK(1)` the way the reference reports its
/// optimal/used workspace; a zero-length `work` is left alone.
pub fn set_work1<
    T: fortran_array::prelude::Scalar<Real = R>,
    R: fortran_array::prelude::RealScalar,
>(
    work: &mut fortran_array::prelude::FortranArray<T>,
    v: i32,
) {
    use fortran_array::prelude::BaseArray;
    if let Some(w) = work.get_data_mut().first_mut() {
        *w = T::from_real(<R as num_core::NumCast>::from(v).unwrap());
    }
}

/// Fortran `MAX(a, b)` exactly as gfortran evaluates it: `a > b ? a : b`.
///
/// For finite values this is the ordinary maximum. With a NaN it differs from
/// `f64::max` (which discards the NaN): a NaN `b` is returned, a NaN `a` is
/// replaced by `b`. Routines whose NaN handling the reference defines through
/// `MAX`/`MIN` (`lasq1`, `las2`, ...) must use this to stay bit-exact.
#[inline]
pub fn gmax<T: PartialOrd>(a: T, b: T) -> T {
    if a > b { a } else { b }
}

/// Method form of [`gmax`]/[`gmin`], so `a.max(b)` call sites can become
/// `a.gmax(b)` without restructuring the expression.
pub trait GfMaxMin: PartialOrd + Sized {
    /// Fortran `MAX(self, other)`; see [`gmax`].
    #[inline]
    fn gmax(self, other: Self) -> Self {
        gmax(self, other)
    }
    /// Fortran `MIN(self, other)`; see [`gmin`].
    #[inline]
    fn gmin(self, other: Self) -> Self {
        gmin(self, other)
    }
}

impl<T: PartialOrd> GfMaxMin for T {}

/// Fortran `MIN(a, b)` as gfortran evaluates it: `a < b ? a : b`.
#[inline]
pub fn gmin<T: PartialOrd>(a: T, b: T) -> T {
    if a < b { a } else { b }
}
