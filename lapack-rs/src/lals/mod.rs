//! Divide-and-conquer least squares kernels: `lals0`, `lalsa`, `lalsd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lals0` applies back the multiplying factors of either the left or right singular vector matrix of a diagonal matrix appended by a row to the right hand side matrix `B` in solving the least squares problem using the divide-and-conquer SVD approach; `lalsa` is the intermediate step in solving the least squares problem by computing the SVD of the coefficient matrix in compact form; `lalsd` uses the singular value decomposition of `A` to solve the least squares problem of finding `X` to minimize the Euclidean norm of each column of `A*X - B`, where `A` is `n`-by-`n` upper bidiagonal.
//!
//! # Arguments
//! As in the reference; `work`/`iwork`/`rwork` are workspace arrays.
//!
//! # Errors
//! The dimension arguments.
//!
//! # Returns
//! `lals0`, `lalsa`: `Ok(())`; `lalsd`: `Ok((rank, info))` with a positive `info` when the SVD did not converge.

mod cplx32;
mod cplx64;
mod real32;
mod real64;

pub use self::cplx32::*;
pub use self::cplx64::*;
pub use self::real32::*;
pub use self::real64::*;
