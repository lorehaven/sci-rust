//! SVD with a QR preconditioner and rank determination: `gesvdq`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the singular value decomposition of a general `m`-by-`n` matrix `A` (`m >= n`) with a preconditioned approach: a QR factorization with column pivoting, optionally an LQ factorization of the triangular factor, and then `gesvd`. Optionally the numerical rank is determined and the singular values are returned with a requested accuracy.
//!
//! # Arguments
//! `joba`, `jobp`, `jobr`, `jobu`, `jobv` are the reference option characters (kept as `char`); `work`/`cwork`, `rwork` and `iwork` are workspaces whose lengths are the reference's `lwork` and friends.
//!
//! # Errors
//! The dimension arguments and the workspace lengths.
//!
//! # Returns
//! `Ok((numrank, info))`.
//!
//! The `*_work_size` functions return the reference's workspace-query results `(iwork(1), work(1), work(2), rwork(1))`: the minimal `liwork`, the optimal and the minimal `lwork` (`lcwork`), and the minimal `lrwork`.

mod cgesvdq;
mod dgesvdq;
mod sgesvdq;
mod zgesvdq;

pub use self::cgesvdq::*;
pub use self::dgesvdq::*;
pub use self::sgesvdq::*;
pub use self::zgesvdq::*;
