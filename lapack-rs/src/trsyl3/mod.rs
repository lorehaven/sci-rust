//! Blocked Sylvester equation solver and multiple right hand side triangular solver: `trsyl3`, `latrs3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trsyl3` solves the real or complex Sylvester matrix equation `op(A)*X + X*op(B) = scale*C` or `op(A)*X - X*op(B) = scale*C` for quasi-triangular (triangular) `A` and `B` with a blocked algorithm that prevents overflow by scaling blocks; `latrs3` solves `A*x = s*b` or `A^T*x = s*b` (or the conjugate transpose) for `x` with a triangular `A` and several right hand sides, with scaling to prevent overflow (a level-3 variant of `latrs`).
//!
//! # Arguments
//! As in the reference; `swork` (`trsyl3`) and `work` (`latrs3`, whose length is `lwork`) are workspace.
//!
//! # Errors
//! The dimension arguments and the workspace sizes.
//!
//! # Returns
//! `trsyl3`: `Ok((scale, info))`; `latrs3`: `Ok(())`.

mod cplx32;
mod cplx64;
mod real32;
mod real64;

pub use self::cplx32::*;
pub use self::cplx64::*;
pub use self::real32::*;
pub use self::real64::*;
