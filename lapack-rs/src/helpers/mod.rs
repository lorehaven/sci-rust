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

/// The reference BLAS CABS1 magnitude.
pub mod abs1;

/// Complex elementary operations matching the Fortran intrinsics.
pub mod complex_math;

/// Complex conjugation for real and complex element types.
pub mod conjugate;
