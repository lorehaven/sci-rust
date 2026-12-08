//! Bidiagonal SVD by MRRR on the Golub-Kahan matrix: `bdsvdmr3` and its building blocks.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `bdsvdmr3` computes the singular values and, optionally, the singular vectors of a real upper or lower bidiagonal matrix `B` by the MRRR algorithm (multiple relatively robust representations) applied to its Golub-Kahan tridiagonal matrix `T_GK` of order `2n`, whose eigenvalues are plus and minus the singular values of `B` and whose eigenvectors interleave the left and right singular vectors. It can return all singular values, those in an interval (`range = Value`), or by index (`range = Index`). If the MRRR path reports a failure or its output fails a finiteness audit, it falls back to `bdsdc`; `iwork[1]` records which path ran (`1` MRRR, `2` fallback after a failure, `3` fallback after the audit).
//!
//! The module also holds the pieces: `bdtgk` (forms `T_GK` and its Gerschgorin intervals), `lar1v_tgk` / `lar1v2_tgk` (twisted-factorization eigenvector computation, one or two shifts at once), `larrb_tgk` with its Sturm-count helpers `larrbtgk_sturm_slow` and `larrbtgk_sturm4` (bisection refinement), `larrf_tgk` (a new shifted representation), `larrv_tgk` (the MRRR eigenvector tree), `bsort` (sort singular values and vectors into decreasing order) and `bdsvdmr3_work`, the all-singular-values workhorse.
//!
//! # Arguments
//! - `uplo`, `jobz`, `range`, `n`, `d`, `e`, `vl`, `vu`, `il`, `iu`: the bidiagonal `B` (diagonal `d`, off-diagonal `e`), whether vectors are wanted and which singular values.
//! - `s`: `[out]` the selected singular values in decreasing order. `z`: `[out]` with `jobz = Vectors`, `U` in rows `1..=n` and `V` in rows `n+1..=2n`.
//! - `work`, `iwork`: workspaces; use `bdsvdmr3_work_size` (driver) or `bdsvdmr3_work_work_size` for the lengths.
//!
//! # Errors
//! Validates the options and dimensions as the reference does.
//!
//! # Returns
//! `Ok((ns, info))`: the number of singular values found and the status.

mod real32;
mod real64;

pub use self::real32::*;
pub use self::real64::*;
