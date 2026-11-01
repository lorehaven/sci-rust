//! Solves a symmetric (Hermitian) indefinite system with the Bunch-Kaufman
//! factors from `sytrf` (`sytrs`, `hetrs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytrs` solves `A·X = B` with the factorization `A = U·D·Uᵀ` or
//! `L·D·Lᵀ` (`Uᴴ`, `Lᴴ` for `hetrs`) from [`crate::sytrf`].
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `ipiv`: The system and its factors.
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5) and `ldb` (8).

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

use crate::blas::gemv::gemv_s;
use crate::blas::ger::ger_s;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::options::{Trans, Uplo};
use crate::pttrf::PtElem;

pub(crate) fn check(n: i32, nrhs: i32, lda: i32, ldb: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            3,
            "NRHS must be non-negative",
        ));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDB must be at least max(1, N)",
        ));
    }
    Ok(())
}

macro_rules! sytrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<()> {
            check(n, nrhs, lda, ldb)?;
            sytrs::<$t>($herm, uplo, n as usize, nrhs as usize, a.get_data(), lda as usize, ipiv.get_data(), b.get_data_mut(), ldb as usize);
            Ok(())
        }
    };
}

sytrs_wrapper!(
    /// Real Single Precision implementation of sytrs
    ssytrs,
    f32,
    false
);
sytrs_wrapper!(
    /// Real Double Precision implementation of sytrs
    dsytrs,
    f64,
    false
);
sytrs_wrapper!(
    /// Complex Single Precision implementation of sytrs (symmetric)
    csytrs,
    Complex<f32>,
    false
);
sytrs_wrapper!(
    /// Complex Double Precision implementation of sytrs (symmetric)
    zsytrs,
    Complex<f64>,
    false
);
sytrs_wrapper!(
    /// Complex Single Precision implementation of hetrs (Hermitian)
    chetrs,
    Complex<f32>,
    true
);
sytrs_wrapper!(
    /// Complex Double Precision implementation of hetrs (Hermitian)
    zhetrs,
    Complex<f64>,
    true
);

/// `B(arow.., :) -= x · B(yrow, :)ᵀ` (the unconjugated `GER`).
pub(crate) fn ger_sub<T: Scalar + Number>(
    m: usize,
    nrhs: usize,
    x: &[T],
    b: &mut [T],
    yrow: usize,
    arow: usize,
    ldb: usize,
) {
    if m == 0 {
        return;
    }
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let y = vget(b, yrow - 1, ldb, nrhs);
    let _ = ger_s(
        false,
        m as i32,
        nrhs as i32,
        mone,
        x,
        0,
        1,
        y.get_data(),
        0,
        1,
        b,
        arow - 1,
        ldb as i32,
    );
}

/// `B(yrow, :) -= B(arow.., :)ᵀ(ᴴ) · x`.
pub(crate) fn gemv_sub<T: Scalar + Number>(
    herm: bool,
    m: usize,
    nrhs: usize,
    x: &[T],
    b: &mut [T],
    yrow: usize,
    arow: usize,
    ldb: usize,
) {
    if m == 0 {
        return;
    }
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let mut y = vget(b, yrow - 1, ldb, nrhs);
    if herm {
        for v in y.get_data_mut().iter_mut().take(nrhs) {
            *v = v.conjugate();
        }
    }
    let tr = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let _ = gemv_s(
        tr,
        m as i32,
        nrhs as i32,
        mone,
        b,
        arow - 1,
        ldb as i32,
        x,
        0,
        1,
        T::one(),
        y.get_data_mut(),
        0,
        1,
    );
    if herm {
        for v in y.get_data_mut().iter_mut().take(nrhs) {
            *v = v.conjugate();
        }
    }
    vput(b, yrow - 1, ldb, nrhs, &y);
}

pub(crate) fn swap_rows<T: Copy>(b: &mut [T], r1: usize, r2: usize, nrhs: usize, ldb: usize) {
    for c in 0..nrhs {
        b.swap((r1 - 1) + c * ldb, (r2 - 1) + c * ldb);
    }
}

/// The solve kernel.
/// `cnt` entries of column `j` of `a` from row `i` (1-based), without a copy.
pub(crate) fn column<T>(a: &[T], lda: usize, i: usize, j: usize, cnt: usize) -> &[T] {
    &a[(i - 1) + (j - 1) * lda..][..cnt]
}

pub(crate) fn sytrs<T: PtElem>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &[T],
    lda: usize,
    ipiv: &[i32],
    b: &mut [T],
    ldb: usize,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let one = T::one();
    let ra = |i: usize, j: usize| a[(i - 1) + (j - 1) * lda];
    let col = |i: usize, j: usize, cnt: usize| column(a, lda, i, j, cnt);
    let scale_row = |b: &mut [T], row: usize, a_kk: T| {
        if herm {
            let s = <T::Real as num_core::One>::one() / a_kk.real_part();
            for c in 0..nrhs {
                b[(row - 1) + c * ldb] = b[(row - 1) + c * ldb].scale_real(s);
            }
        } else {
            let r = one.fortran_div(a_kk);
            for c in 0..nrhs {
                b[(row - 1) + c * ldb] = r * b[(row - 1) + c * ldb];
            }
        }
    };
    let cj = |z: T| if herm { z.conjugate() } else { z };
    if uplo == Uplo::Upper {
        let mut k = n;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap_rows(b, k, kp, nrhs, ldb);
                }
                ger_sub(k - 1, nrhs, col(1, k, k - 1), b, k, 1, ldb);
                scale_row(b, k, ra(k, k));
                k -= 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                if kp != k - 1 {
                    swap_rows(b, k - 1, kp, nrhs, ldb);
                }
                if k > 2 {
                    ger_sub(k - 2, nrhs, col(1, k, k - 2), b, k, 1, ldb);
                    ger_sub(k - 2, nrhs, col(1, k - 1, k - 2), b, k - 1, 1, ldb);
                }
                let akm1k = ra(k - 1, k);
                let akm1 = ra(k - 1, k - 1).fortran_div(if herm { akm1k } else { akm1k });
                let ak = ra(k, k).fortran_div(cj(akm1k));
                let denom = akm1 * ak - one;
                for j in 0..nrhs {
                    let (i1, i2) = ((k - 2) + j * ldb, (k - 1) + j * ldb);
                    let bkm1 = b[i1].fortran_div(akm1k);
                    let bk = b[i2].fortran_div(cj(akm1k));
                    b[i1] = (ak * bkm1 - bk).fortran_div(denom);
                    b[i2] = (akm1 * bk - bkm1).fortran_div(denom);
                }
                k -= 2;
            }
            if k < 1 {
                break;
            }
        }
        let mut k = 1;
        while k <= n {
            if ipiv[k - 1] > 0 {
                if !herm || k > 1 {
                    gemv_sub(herm, k - 1, nrhs, col(1, k, k - 1), b, k, 1, ldb);
                }
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap_rows(b, k, kp, nrhs, ldb);
                }
                k += 1;
            } else {
                if !herm || k > 1 {
                    gemv_sub(herm, k - 1, nrhs, col(1, k, k - 1), b, k, 1, ldb);
                    gemv_sub(herm, k - 1, nrhs, col(1, k + 1, k - 1), b, k + 1, 1, ldb);
                }
                let kp = (-ipiv[k - 1]) as usize;
                if kp != k {
                    swap_rows(b, k, kp, nrhs, ldb);
                }
                k += 2;
            }
        }
    } else {
        let mut k = 1;
        while k <= n {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap_rows(b, k, kp, nrhs, ldb);
                }
                if k < n {
                    ger_sub(n - k, nrhs, col(k + 1, k, n - k), b, k, k + 1, ldb);
                }
                scale_row(b, k, ra(k, k));
                k += 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                if kp != k + 1 {
                    swap_rows(b, k + 1, kp, nrhs, ldb);
                }
                if k + 1 < n {
                    ger_sub(n - k - 1, nrhs, col(k + 2, k, n - k - 1), b, k, k + 2, ldb);
                    ger_sub(
                        n - k - 1,
                        nrhs,
                        col(k + 2, k + 1, n - k - 1),
                        b,
                        k + 1,
                        k + 2,
                        ldb,
                    );
                }
                let akm1k = ra(k + 1, k);
                let akm1 = ra(k, k).fortran_div(cj(akm1k));
                let ak = ra(k + 1, k + 1).fortran_div(akm1k);
                let denom = akm1 * ak - one;
                for j in 0..nrhs {
                    let (i1, i2) = ((k - 1) + j * ldb, k + j * ldb);
                    let bkm1 = b[i1].fortran_div(cj(akm1k));
                    let bk = b[i2].fortran_div(akm1k);
                    b[i1] = (ak * bkm1 - bk).fortran_div(denom);
                    b[i2] = (akm1 * bk - bkm1).fortran_div(denom);
                }
                k += 2;
            }
        }
        let mut k = n;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                if k < n {
                    gemv_sub(herm, n - k, nrhs, col(k + 1, k, n - k), b, k, k + 1, ldb);
                }
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap_rows(b, k, kp, nrhs, ldb);
                }
                k -= 1;
            } else {
                if k < n {
                    gemv_sub(herm, n - k, nrhs, col(k + 1, k, n - k), b, k, k + 1, ldb);
                    gemv_sub(
                        herm,
                        n - k,
                        nrhs,
                        col(k + 1, k - 1, n - k),
                        b,
                        k - 1,
                        k + 1,
                        ldb,
                    );
                }
                let kp = (-ipiv[k - 1]) as usize;
                if kp != k {
                    swap_rows(b, k, kp, nrhs, ldb);
                }
                k -= 2;
            }
            if k < 1 {
                break;
            }
        }
    }
}
