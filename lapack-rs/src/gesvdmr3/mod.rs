//! Singular value decomposition by MRRR: `gesvdmr3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the singular value decomposition `A = U * S * V^T` (`V^H` for complex) of a general `m` by `n` matrix by reducing it to bidiagonal form (preceded by a QR or LQ factorization when `m >> n` or `n >> m`) and solving the bidiagonal problem with MRRR on its Golub-Kahan matrix ([`crate::bdsvdmr3`]). Unlike `gesvd` it can return only the singular values in an interval (`range = Value`) or with a given index range (`range = Index`).
//!
//! # Arguments
//! - `jobu`, `jobvt`: `EigJob::Vectors` to return the left / right singular vectors, `EigJob::NoVectors` otherwise.
//! - `range`: `All`, the interval `(vl, vu]`, or the indices `il..=iu`.
//! - `a`: `[in,out]` the matrix, destroyed. `s`: `[out]` the `ns` selected singular values in decreasing order. `u`, `vt`: `[out]` the vectors.
//! - `work` (and `rwork` for complex) and `iwork`: workspaces; use `gesvdmr3_work_size` for the lengths.
//!
//! # Errors
//! Validates the options and dimensions as the reference does.
//!
//! # Returns
//! `Ok((ns, info))`: the number of singular values found, and the status (`> 0` if the bidiagonal solver failed).

mod cplx32;
mod cplx64;
mod real32;
mod real64;

pub use self::cplx32::*;
pub use self::cplx64::*;
pub use self::real32::*;
pub use self::real64::*;
