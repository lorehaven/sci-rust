//! Solves a symmetric (Hermitian) indefinite system `A·X = B` (`sysv`,
//! `hesv`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sysv` factors with [`crate::sytrf`] and solves with [`crate::sytrs`], or
//! with [`crate::sytrs2`] when `work` has at least `n` entries.
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`: The system (overwritten by the factors).
//! - `ipiv`: `[out]` the pivot details.
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//! - `work`: Scratch of at least 1 entry (see the `*_work_size` functions).
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5), `ldb` (8) and that `work` is not
//! empty (10).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `D(i,i)` is exactly zero.

#![allow(
    clippy::needless_late_init,
    clippy::range_plus_one,
    clippy::branches_sharing_code,
    clippy::cast_lossless,
    clippy::if_same_then_else,
    clippy::useless_let_if_seq,
    clippy::cast_precision_loss,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jsv::Jsv;
use crate::ilaenv::ilaenv;
use crate::options::Uplo;
use crate::pttrf::PtElem;
use crate::sytrf::sytrf;
use crate::sytrs::{check, sytrs};
use crate::sytrs2::sytrs2;

macro_rules! sysv_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $herm:expr, $sname:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            check(n, nrhs, lda, ldb)?;
            if work.get_data().is_empty() {
                return Err(LapackError::invalid_argument(10, "LWORK must be at least 1"));
            }
            Ok(sysv::<$t>($herm, $sname, uplo, n as usize, nrhs as usize, a.get_data_mut(), lda as usize, ipiv.get_data_mut(), b.get_data_mut(), ldb as usize, work.get_data_mut()))
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> usize {
            if n == 0 {
                return 1;
            }
            let nb = ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1);
            1.max(n.max(0) as usize * nb.max(0) as usize)
        }
    };
}

sysv_wrapper!(
    /// Real Single Precision implementation of sysv
    ssysv,
    ssysv_work_size,
    f32,
    false,
    "SSYTRF"
);
sysv_wrapper!(
    /// Real Double Precision implementation of sysv
    dsysv,
    dsysv_work_size,
    f64,
    false,
    "DSYTRF"
);
sysv_wrapper!(
    /// Complex Single Precision implementation of sysv (symmetric)
    csysv,
    csysv_work_size,
    Complex<f32>,
    false,
    "CSYTRF"
);
sysv_wrapper!(
    /// Complex Double Precision implementation of sysv (symmetric)
    zsysv,
    zsysv_work_size,
    Complex<f64>,
    false,
    "ZSYTRF"
);
sysv_wrapper!(
    /// Complex Single Precision implementation of hesv (Hermitian)
    chesv,
    chesv_work_size,
    Complex<f32>,
    true,
    "CHETRF"
);
sysv_wrapper!(
    /// Complex Double Precision implementation of hesv (Hermitian)
    zhesv,
    zhesv_work_size,
    Complex<f64>,
    true,
    "ZHETRF"
);

#[allow(clippy::too_many_arguments)]
fn sysv<T>(
    herm: bool,
    name: &str,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    b: &mut [T],
    ldb: usize,
    work: &mut [T],
) -> i32
where
    T: PtElem + Jsv,
    T::Real: num_core::Float,
{
    let lwork = work.len();
    let lwkopt = if n == 0 {
        1
    } else {
        let nb = ilaenv(
            1,
            name,
            if uplo == Uplo::Upper { "U" } else { "L" },
            n as i32,
            -1,
            -1,
            -1,
        );
        1.max(n * nb.max(0) as usize)
    };
    let info = sytrf::<T>(herm, name, uplo, n, a, lda, ipiv, work, lwork);
    if info == 0 {
        if lwork < n {
            sytrs::<T>(herm, uplo, n, nrhs, a, lda, ipiv, b, ldb);
        } else {
            sytrs2::<T>(herm, uplo, n, nrhs, a, lda, ipiv, b, ldb, work);
        }
    }
    work[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    info
}
