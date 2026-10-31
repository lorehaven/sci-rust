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

pub(crate) mod packed;
pub(crate) mod rfpwin;
pub(crate) mod rfs;
pub(crate) mod win;
