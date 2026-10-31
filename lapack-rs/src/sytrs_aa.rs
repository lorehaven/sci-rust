//! Solves with an Aasen factorization: `sytrs_aa`, `sysv_aa`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytrs_aa` (`hetrs_aa`) solves `A·X = B` with the factorization computed by
//! `sytrf_aa` (`hetrf_aa`); `sysv_aa` (`hesv_aa`) factors and solves.
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `ipiv`, `b`, `ldb`: As in the reference.
//! - `work`: At least `max(1, 3n - 2)` entries (`max(1, 2n, 3n - 2)` for
//!   `sysv_aa`, and the preferred block size needs `sytrf_aa_work_size`).
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5), `ldb` (8) and `work` (10).
//!
//! # Returns
//! `Ok(info)`: a positive `info` is a zero pivot of the tridiagonal solve.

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

use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::gtsv::{gtsv_complex, gtsv_real};
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jsv::Jsv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::pttrf::PtElem;
use crate::sytrf_aa::{sytrf_aa, sytrf_aa_lwkopt};

fn sytrs_aa<T: PtElem>(
    herm: bool,
    cplx: bool,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &[T],
    lda: usize,
    ipiv: &[i32],
    b: &mut [T],
    ldb: usize,
) -> i32 {
    if n == 0 || nrhs == 0 {
        return 0;
    }
    let one = T::one();
    let upper = uplo == Uplo::Upper;
    let ga = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let tt = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let swaps = |b: &mut [T], k: usize| {
        let kp = ipiv[k - 1] as usize;
        if kp != k {
            for c in 0..nrhs {
                b.swap((k - 1) + c * ldb, (kp - 1) + c * ldb);
            }
        }
    };
    // Unit-triangular solve with the (n-1)x(n-1) block at A(r0, c0) on B(2:n, :).
    let tri = |b: &mut [T], ul: Uplo, tr: Trans, o: usize| {
        let ab = block(a, o, lda, n - 1, n - 1);
        let mut bb = block(b, 1, ldb, n - 1, nrhs);
        let _ = trsm(
            Side::Left,
            ul,
            tr,
            Diag::Unit,
            (n - 1) as i32,
            nrhs as i32,
            one,
            &ab,
            (n - 1).max(1) as i32,
            &mut bb,
            (n - 1).max(1) as i32,
        );
        put_block(b, 1, ldb, n - 1, nrhs, &bb);
    };
    let (ul, first, last, off) = if upper {
        (Uplo::Upper, tt, Trans::NoTranspose, ga(1, 2))
    } else {
        (Uplo::Lower, Trans::NoTranspose, tt, ga(2, 1))
    };
    if n > 1 {
        for k in 1..=n {
            swaps(b, k);
        }
        tri(b, ul, first, off);
    }
    // Tridiagonal T: diagonal in WORK(N..), off-diagonals in WORK(1..) and WORK(2N..).
    let mut wk = vec![T::zero(); 3 * n];
    for i in 0..n {
        wk[n - 1 + i] = a[ga(i + 1, i + 1)];
    }
    for i in 0..n.saturating_sub(1) {
        let v = if upper {
            a[ga(i + 1, i + 2)]
        } else {
            a[ga(i + 2, i + 1)]
        };
        wk[i] = v;
        wk[2 * n - 1 + i] = v;
    }
    if herm {
        let o = if upper { 0 } else { 2 * n - 1 };
        for t in 0..n.saturating_sub(1) {
            wk[o + t] = wk[o + t].conjugate();
        }
    }
    let info = {
        let (dl, rest) = wk.split_at_mut(n - 1);
        let (d, du) = rest.split_at_mut(n);
        if cplx {
            gtsv_complex(n, nrhs, dl, d, du, b, ldb)
        } else {
            gtsv_real(n, nrhs, dl, d, du, b, ldb)
        }
    };
    if n > 1 {
        tri(b, ul, last, off);
        for k in (1..=n).rev() {
            swaps(b, k);
        }
    }
    info
}

macro_rules! sytrs_aa_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $cplx:expr, $csym:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(3, "NRHS must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(8, "LDB must be at least max(1, N)"));
            }
            let lwkmin = if !$csym && n.min(nrhs) == 0 { 1 } else { 1.max(3 * n - 2) };
            if (work.get_data().len() as i64) < i64::from(lwkmin) {
                return Err(LapackError::invalid_argument(10, "LWORK is too small"));
            }
            Ok(sytrs_aa::<$t>(
                $herm, $cplx, uplo, n as usize, nrhs as usize, a.get_data(), lda as usize,
                ipiv.get_data(), b.get_data_mut(), ldb as usize,
            ))
        }
    };
}

sytrs_aa_wrapper!(
    /// Real Single Precision implementation of `sytrs_aa`
    ssytrs_aa,
    f32,
    false,
    false,
    false
);
sytrs_aa_wrapper!(
    /// Real Double Precision implementation of `sytrs_aa`
    dsytrs_aa,
    f64,
    false,
    false,
    false
);
sytrs_aa_wrapper!(
    /// Complex Single Precision implementation of `sytrs_aa` (symmetric)
    csytrs_aa,
    Complex<f32>,
    false,
    true,
    true
);
sytrs_aa_wrapper!(
    /// Complex Double Precision implementation of `sytrs_aa` (symmetric)
    zsytrs_aa,
    Complex<f64>,
    false,
    true,
    true
);
sytrs_aa_wrapper!(
    /// Complex Single Precision implementation of `hetrs_aa` (Hermitian)
    chetrs_aa,
    Complex<f32>,
    true,
    true,
    false
);
sytrs_aa_wrapper!(
    /// Complex Double Precision implementation of `hetrs_aa` (Hermitian)
    zhetrs_aa,
    Complex<f64>,
    true,
    true,
    false
);

fn sysv_aa<T: PtElem + Jsv>(
    herm: bool,
    cplx: bool,
    csym: bool,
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
) -> i32 {
    let ni = n as i32;
    let lwkmin = 1.max(2 * ni).max(3 * ni - 2) as usize;
    let sytrs_min = if !csym && n.min(nrhs) == 0 {
        1
    } else {
        1.max(3 * ni - 2) as usize
    };
    let lwkopt = lwkmin
        .max(sytrf_aa_lwkopt(csym, name, uplo, ni))
        .max(sytrs_min);
    sytrf_aa::<T>(herm, name, csym, uplo, n, a, lda, ipiv, work);
    let info = sytrs_aa::<T>(herm, cplx, uplo, n, nrhs, a, lda, ipiv, b, ldb);
    work[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    info
}

macro_rules! sysv_aa_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $cplx:expr, $csym:expr, $sname:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32,
            ipiv: &mut FortranArray<i32>, b: &mut FortranArray<$t>, ldb: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(3, "NRHS must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(8, "LDB must be at least max(1, N)"));
            }
            if (work.get_data().len() as i64) < i64::from(1.max(2 * n).max(3 * n - 2)) {
                return Err(LapackError::invalid_argument(10, "LWORK is too small"));
            }
            Ok(sysv_aa::<$t>(
                $herm, $cplx, $csym, $sname, uplo, n as usize, nrhs as usize, a.get_data_mut(),
                lda as usize, ipiv.get_data_mut(), b.get_data_mut(), ldb as usize,
                work.get_data_mut(),
            ))
        }
    };
}

sysv_aa_wrapper!(
    /// Real Single Precision implementation of `sysv_aa`
    ssysv_aa,
    f32,
    false,
    false,
    false,
    "SSYTRF_AA"
);
sysv_aa_wrapper!(
    /// Real Double Precision implementation of `sysv_aa`
    dsysv_aa,
    f64,
    false,
    false,
    false,
    "DSYTRF_AA"
);
sysv_aa_wrapper!(
    /// Complex Single Precision implementation of `sysv_aa` (symmetric)
    csysv_aa,
    Complex<f32>,
    false,
    true,
    true,
    "CSYTRF_AA"
);
sysv_aa_wrapper!(
    /// Complex Double Precision implementation of `sysv_aa` (symmetric)
    zsysv_aa,
    Complex<f64>,
    false,
    true,
    true,
    "ZSYTRF_AA"
);
sysv_aa_wrapper!(
    /// Complex Single Precision implementation of `hesv_aa` (Hermitian)
    chesv_aa,
    Complex<f32>,
    true,
    true,
    false,
    "CHETRF_AA"
);
sysv_aa_wrapper!(
    /// Complex Double Precision implementation of `hesv_aa` (Hermitian)
    zhesv_aa,
    Complex<f64>,
    true,
    true,
    false,
    "ZHETRF_AA"
);
