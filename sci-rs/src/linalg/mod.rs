//! `scipy.linalg`.

/// `scipy.linalg.LinAlgError` (`numpy.linalg.LinAlgError`): an error with kind [`crate::ErrorKind::LinAlg`].
pub type LinAlgError = crate::NumError;

mod balance;
mod banded;
mod basic;
mod cossin;
mod decomp;
mod decomp2;
mod frechet;
mod glue;
pub mod interpolative;
mod logm;
mod matfuncs;
mod matfuncs2;
mod qr_ext;
mod qz;
mod riccati;
mod solvers;
mod special_matrices;
mod toeplitz;

pub use balance::*;
pub(crate) use banded::solve_band_columns;
pub use banded::*;
pub use basic::*;
pub use cossin::cossin;
pub use decomp::*;
pub use decomp2::*;
pub use frechet::*;
pub use logm::*;
pub use matfuncs::*;
pub use matfuncs2::*;
pub use qr_ext::*;
pub use qz::*;
pub use riccati::*;
pub use solvers::*;
pub use special_matrices::*;
pub use toeplitz::*;
