//! `scipy.linalg`.

mod basic;
mod decomp;
mod decomp2;
mod glue;
mod matfuncs;
mod matfuncs2;
mod solvers;
mod special_matrices;
mod toeplitz;

pub use basic::*;
pub use decomp::*;
pub use decomp2::*;
pub use matfuncs::*;
pub use matfuncs2::*;
pub use solvers::*;
pub use special_matrices::*;
pub use toeplitz::*;
