//! Solves with a two-stage Aasen factorization: `sytrs_aa_2stage`, `sysv_aa_2stage`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytrs_aa_2stage` (`hetrs_aa_2stage`) solves `A·X = B` with the
//! factorization computed by `sytrf_aa_2stage` (`hetrf_aa_2stage`);
//! `sysv_aa_2stage` (`hesv_aa_2stage`) factors and solves.
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `tb`, `ipiv`, `ipiv2`, `b`, `ldb`: As in
//!   the reference; `tb.len()` is `ltb`.
//! - `work`: (`sysv` only) at least `n` entries.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5), `ltb` (7), `ldb` (11) and, for
//! `sysv`, `work` (13).
//!
//! # Returns
//! `Ok(info)`: a positive `info` is an exactly singular `T`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gbtrs::gbtrs;
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::laswp::laswp;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::pttrf::PtElem;
use crate::sytrf_aa_2stage::{Kind, sytrf_aa_2stage, sytrf_aa_2stage_work_size, tr};

fn sytrs_aa_2stage<T: PtElem>(
    kind: Kind,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &[T],
    lda: usize,
    tb: &[T],
    ipiv: &[i32],
    ipiv2: &[i32],
    b: &mut [T],
    ldb: usize,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let upper = uplo == Uplo::Upper;
    let nb = tb[0].real_part();
    let nb = <usize as num_core::NumCast>::from(nb).unwrap_or(0);
    let ldtb = tb.len() / n;
    let tt = if kind == Kind::Herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let cplx = kind != Kind::Real;
    let m = n.saturating_sub(nb);
    let swap = |b: &mut [T], inc: i32| {
        let mut bb = block(b, 0, ldb, n, nrhs);
        let ip = FortranArray::new(ipiv, &[ipiv.len().max(1)]);
        laswp(
            nrhs as i32,
            &mut bb,
            n.max(1) as i32,
            nb as i32 + 1,
            n as i32,
            &ip,
            inc,
        );
        put_block(b, 0, ldb, n, nrhs, &bb);
    };
    let ao = if upper { nb * lda } else { nb };
    let (first, last) = if upper {
        (tt, Trans::NoTranspose)
    } else {
        (Trans::NoTranspose, tt)
    };
    let ul = if upper { Uplo::Upper } else { Uplo::Lower };
    if n > nb {
        swap(b, 1);
        let ab = block(a, ao, lda, m, m);
        tr(Side::Left, ul, first, Diag::Unit, m, nrhs, &ab, b, nb, ldb);
    }
    gbtrs(
        cplx,
        Trans::NoTranspose,
        n as i32,
        nb as i32,
        nb as i32,
        nrhs as i32,
        tb,
        ldtb as i32,
        ipiv2,
        b,
        ldb as i32,
    );
    if n > nb {
        let ab = block(a, ao, lda, m, m);
        tr(Side::Left, ul, last, Diag::Unit, m, nrhs, &ab, b, nb, ldb);
        swap(b, -1);
    }
}

macro_rules! sytrs_aa_2stage_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $kind:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32, tb: &FortranArray<$t>,
            ipiv: &FortranArray<i32>, ipiv2: &FortranArray<i32>, b: &mut FortranArray<$t>,
            ldb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(3, "NRHS must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if (tb.get_data().len() as i64) < i64::from(4 * n) {
                return Err(LapackError::invalid_argument(7, "LTB is too small"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(11, "LDB must be at least max(1, N)"));
            }
            sytrs_aa_2stage::<$t>(
                $kind, uplo, n as usize, nrhs as usize, a.get_data(), lda as usize,
                tb.get_data(), ipiv.get_data(), ipiv2.get_data(), b.get_data_mut(), ldb as usize,
            );
            Ok(0)
        }
    };
}

sytrs_aa_2stage_wrapper!(
    /// Real Single Precision implementation of `sytrs_aa_2stage`
    ssytrs_aa_2stage,
    f32,
    Kind::Real
);
sytrs_aa_2stage_wrapper!(
    /// Real Double Precision implementation of `sytrs_aa_2stage`
    dsytrs_aa_2stage,
    f64,
    Kind::Real
);
sytrs_aa_2stage_wrapper!(
    /// Complex Single Precision implementation of `sytrs_aa_2stage` (symmetric)
    csytrs_aa_2stage,
    Complex<f32>,
    Kind::CSym
);
sytrs_aa_2stage_wrapper!(
    /// Complex Double Precision implementation of `sytrs_aa_2stage` (symmetric)
    zsytrs_aa_2stage,
    Complex<f64>,
    Kind::CSym
);
sytrs_aa_2stage_wrapper!(
    /// Complex Single Precision implementation of `hetrs_aa_2stage` (Hermitian)
    chetrs_aa_2stage,
    Complex<f32>,
    Kind::Herm
);
sytrs_aa_2stage_wrapper!(
    /// Complex Double Precision implementation of `hetrs_aa_2stage` (Hermitian)
    zhetrs_aa_2stage,
    Complex<f64>,
    Kind::Herm
);

fn sysv_aa_2stage<T: PtElem + Jsv + core::ops::Neg<Output = T>>(
    kind: Kind,
    name: &str,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &mut [T],
    lda: usize,
    tb: &mut [T],
    ipiv: &mut [i32],
    ipiv2: &mut [i32],
    b: &mut [T],
    ldb: usize,
    work: &mut [T],
) -> i32
where
    T::Real: Ops,
{
    let (_, wq) = sytrf_aa_2stage_work_size(uplo, n as i32, kind != Kind::Real);
    let lwkopt = if kind == Kind::CSym {
        wq
    } else {
        wq.max(1.max(n))
    };
    let info = sytrf_aa_2stage::<T>(kind, name, uplo, n, a, lda, tb, ipiv, ipiv2, work);
    let info = if info == 0 {
        sytrs_aa_2stage::<T>(kind, uplo, n, nrhs, a, lda, tb, ipiv, ipiv2, b, ldb);
        0
    } else {
        info
    };
    work[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    info
}

macro_rules! sysv_aa_2stage_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $kind:expr, $sname:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32,
            tb: &mut FortranArray<$t>, ipiv: &mut FortranArray<i32>, ipiv2: &mut FortranArray<i32>,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let csym = $kind == Kind::CSym;
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(3, "NRHS must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if (tb.get_data().len() as i64) < i64::from(if csym { 4 * n } else { 1.max(4 * n) }) {
                return Err(LapackError::invalid_argument(7, "LTB is too small"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(11, "LDB must be at least max(1, N)"));
            } else if (work.get_data().len() as i64) < i64::from(if csym { n } else { 1.max(n) }) {
                return Err(LapackError::invalid_argument(13, "LWORK is too small"));
            }
            Ok(sysv_aa_2stage::<$t>(
                $kind, $sname, uplo, n as usize, nrhs as usize, a.get_data_mut(), lda as usize,
                tb.get_data_mut(), ipiv.get_data_mut(), ipiv2.get_data_mut(), b.get_data_mut(),
                ldb as usize, work.get_data_mut(),
            ))
        }
    };
}

sysv_aa_2stage_wrapper!(
    /// Real Single Precision implementation of `sysv_aa_2stage`
    ssysv_aa_2stage,
    f32,
    Kind::Real,
    "SSYTRF_AA_2STAGE"
);
sysv_aa_2stage_wrapper!(
    /// Real Double Precision implementation of `sysv_aa_2stage`
    dsysv_aa_2stage,
    f64,
    Kind::Real,
    "DSYTRF_AA_2STAGE"
);
sysv_aa_2stage_wrapper!(
    /// Complex Single Precision implementation of `sysv_aa_2stage` (symmetric)
    csysv_aa_2stage,
    Complex<f32>,
    Kind::CSym,
    "CSYTRF_AA_2STAGE"
);
sysv_aa_2stage_wrapper!(
    /// Complex Double Precision implementation of `sysv_aa_2stage` (symmetric)
    zsysv_aa_2stage,
    Complex<f64>,
    Kind::CSym,
    "ZSYTRF_AA_2STAGE"
);
sysv_aa_2stage_wrapper!(
    /// Complex Single Precision implementation of `hesv_aa_2stage` (Hermitian)
    chesv_aa_2stage,
    Complex<f32>,
    Kind::Herm,
    "CHETRF_AA_2STAGE"
);
sysv_aa_2stage_wrapper!(
    /// Complex Double Precision implementation of `hesv_aa_2stage` (Hermitian)
    zhesv_aa_2stage,
    Complex<f64>,
    Kind::Herm,
    "ZHETRF_AA_2STAGE"
);
