//! Solves a symmetric (Hermitian) indefinite system using the converted
//! factors (`sytrs2`, `hetrs2`) and the factor conversion `syconv`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytrs2` solves `A·X = B` with the factorization from [`crate::sytrf`] by
//! converting the factors with `syconv`, using `trsm`, and converting back.
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `ipiv`: The system and its factors
//!   (converted in place and restored on exit).
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//! - `work`: `n` entries of scratch.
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

use crate::error::{LapackError, Result};
use crate::helpers::lu::trsm_two;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::pttrf::PtElem;
use crate::sytrs::check;

macro_rules! syconv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Validates `n` (3) and `lda` (5).
        pub fn $name(
            uplo: Uplo, convert: bool, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            e: &mut FortranArray<$t>,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            syconv(uplo, convert, n as usize, a.get_data_mut(), lda as usize, ipiv.get_data(), e.get_data_mut());
            Ok(())
        }
    };
}

syconv_wrapper!(
    /// Real Single Precision implementation of syconv
    ssyconv,
    f32
);
syconv_wrapper!(
    /// Real Double Precision implementation of syconv
    dsyconv,
    f64
);
syconv_wrapper!(
    /// Complex Single Precision implementation of syconv
    csyconv,
    Complex<f32>
);
syconv_wrapper!(
    /// Complex Double Precision implementation of syconv
    zsyconv,
    Complex<f64>
);

/// `convert = true` is `WAY = 'C'`, otherwise `'R'` (revert).
pub(crate) fn syconv<T: Scalar + Number>(
    uplo: Uplo,
    convert: bool,
    n: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &[i32],
    e: &mut [T],
) {
    if n == 0 {
        return;
    }
    let zero = T::zero();
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let swap_row = |a: &mut [T], r1: usize, r2: usize, j0: usize, j1: usize| {
        for j in j0..=j1 {
            a.swap(ix(r1, j), ix(r2, j));
        }
    };
    if uplo == Uplo::Upper {
        if convert {
            let mut i = n;
            e[0] = zero;
            while i > 1 {
                if ipiv[i - 1] < 0 {
                    e[i - 1] = a[ix(i - 1, i)];
                    e[i - 2] = zero;
                    a[ix(i - 1, i)] = zero;
                    i -= 1;
                } else {
                    e[i - 1] = zero;
                }
                i -= 1;
            }
            let mut i = n as i64;
            while i >= 1 {
                let iu = i as usize;
                if ipiv[iu - 1] > 0 {
                    let ip = ipiv[iu - 1] as usize;
                    if iu < n {
                        swap_row(a, ip, iu, iu + 1, n);
                    }
                } else {
                    let ip = (-ipiv[iu - 1]) as usize;
                    if iu < n {
                        swap_row(a, ip, iu - 1, iu + 1, n);
                    }
                    i -= 1;
                }
                i -= 1;
            }
        } else {
            let mut i = 1;
            while i <= n {
                if ipiv[i - 1] > 0 {
                    let ip = ipiv[i - 1] as usize;
                    if i < n {
                        swap_row(a, ip, i, i + 1, n);
                    }
                } else {
                    let ip = (-ipiv[i - 1]) as usize;
                    i += 1;
                    if i < n {
                        swap_row(a, ip, i - 1, i + 1, n);
                    }
                }
                i += 1;
            }
            let mut i = n;
            while i > 1 {
                if ipiv[i - 1] < 0 {
                    a[ix(i - 1, i)] = e[i - 1];
                    i -= 1;
                }
                i -= 1;
            }
        }
    } else if convert {
        let mut i = 1;
        e[n - 1] = zero;
        while i <= n {
            if i < n && ipiv[i - 1] < 0 {
                e[i - 1] = a[ix(i + 1, i)];
                e[i] = zero;
                a[ix(i + 1, i)] = zero;
                i += 1;
            } else {
                e[i - 1] = zero;
            }
            i += 1;
        }
        let mut i = 1;
        while i <= n {
            if ipiv[i - 1] > 0 {
                let ip = ipiv[i - 1] as usize;
                if i > 1 {
                    swap_row(a, ip, i, 1, i - 1);
                }
            } else {
                let ip = (-ipiv[i - 1]) as usize;
                if i > 1 {
                    swap_row(a, ip, i + 1, 1, i - 1);
                }
                i += 1;
            }
            i += 1;
        }
    } else {
        let mut i = n as i64;
        while i >= 1 {
            let iu = i as usize;
            if ipiv[iu - 1] > 0 {
                let ip = ipiv[iu - 1] as usize;
                if iu > 1 {
                    swap_row(a, iu, ip, 1, iu - 1);
                }
            } else {
                let ip = (-ipiv[iu - 1]) as usize;
                i -= 1;
                let iu = i as usize;
                if iu > 1 {
                    swap_row(a, iu + 1, ip, 1, iu - 1);
                }
            }
            i -= 1;
        }
        let mut i = 1;
        while i < n {
            if ipiv[i - 1] < 0 {
                a[ix(i + 1, i)] = e[i - 1];
                i += 1;
            }
            i += 1;
        }
    }
}

macro_rules! sytrs2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            check(n, nrhs, lda, ldb)?;
            sytrs2::<$t>($herm, uplo, n as usize, nrhs as usize, a.get_data_mut(), lda as usize, ipiv.get_data(), b.get_data_mut(), ldb as usize, work.get_data_mut());
            Ok(())
        }
    };
}

sytrs2_wrapper!(
    /// Real Single Precision implementation of sytrs2
    ssytrs2,
    f32,
    false
);
sytrs2_wrapper!(
    /// Real Double Precision implementation of sytrs2
    dsytrs2,
    f64,
    false
);
sytrs2_wrapper!(
    /// Complex Single Precision implementation of sytrs2 (symmetric)
    csytrs2,
    Complex<f32>,
    false
);
sytrs2_wrapper!(
    /// Complex Double Precision implementation of sytrs2 (symmetric)
    zsytrs2,
    Complex<f64>,
    false
);
sytrs2_wrapper!(
    /// Complex Single Precision implementation of hetrs2 (Hermitian)
    chetrs2,
    Complex<f32>,
    true
);
sytrs2_wrapper!(
    /// Complex Double Precision implementation of hetrs2 (Hermitian)
    zhetrs2,
    Complex<f64>,
    true
);

fn swap_b<T: Copy>(b: &mut [T], r1: usize, r2: usize, nrhs: usize, ldb: usize) {
    for c in 0..nrhs {
        b.swap((r1 - 1) + c * ldb, (r2 - 1) + c * ldb);
    }
}

/// The solve kernel.
pub(crate) fn sytrs2<T: PtElem>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &[i32],
    b: &mut [T],
    ldb: usize,
    work: &mut [T],
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let one = T::one();
    syconv(uplo, true, n, a, lda, ipiv, work);
    let ra = |a: &[T], i: usize, j: usize| a[(i - 1) + (j - 1) * lda];
    let cj = |z: T| if herm { z.conjugate() } else { z };
    let scale_row = |b: &mut [T], row: usize, d: T| {
        if herm {
            let s = <T::Real as num_core::One>::one() / d.real_part();
            for c in 0..nrhs {
                b[(row - 1) + c * ldb] = b[(row - 1) + c * ldb].scale_real(s);
            }
        } else {
            let r = one.fortran_div(d);
            for c in 0..nrhs {
                b[(row - 1) + c * ldb] = r * b[(row - 1) + c * ldb];
            }
        }
    };
    let ct = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    if uplo == Uplo::Upper {
        let mut k = n;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap_b(b, k, kp, nrhs, ldb);
                }
                k -= 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                if k > 1 && kp as i32 == -ipiv[k - 2] {
                    swap_b(b, k - 1, kp, nrhs, ldb);
                }
                k = k.saturating_sub(2);
            }
        }
        trsm_two(
            Side::Left,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::Unit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
        let mut i = n;
        while i >= 1 {
            if ipiv[i - 1] > 0 {
                scale_row(b, i, ra(a, i, i));
            } else if i > 1 && ipiv[i - 2] == ipiv[i - 1] {
                let akm1k = work[i - 1];
                let akm1 = ra(a, i - 1, i - 1).fortran_div(akm1k);
                let ak = ra(a, i, i).fortran_div(cj(akm1k));
                let denom = akm1 * ak - one;
                for j in 0..nrhs {
                    let (i1, i2) = ((i - 2) + j * ldb, (i - 1) + j * ldb);
                    let bkm1 = b[i1].fortran_div(akm1k);
                    let bk = b[i2].fortran_div(cj(akm1k));
                    b[i1] = (ak * bkm1 - bk).fortran_div(denom);
                    b[i2] = (akm1 * bk - bkm1).fortran_div(denom);
                }
                i -= 1;
            }
            if i <= 1 {
                break;
            }
            i -= 1;
        }
        trsm_two(
            Side::Left,
            Uplo::Upper,
            ct,
            Diag::Unit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
        let mut k = 1;
        while k <= n {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap_b(b, k, kp, nrhs, ldb);
                }
                k += 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                if k < n && kp as i32 == -ipiv[k] {
                    swap_b(b, k, kp, nrhs, ldb);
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
                    swap_b(b, k, kp, nrhs, ldb);
                }
                k += 1;
            } else {
                let kp = (-ipiv[k]) as usize;
                if kp as i32 == -ipiv[k - 1] {
                    swap_b(b, k + 1, kp, nrhs, ldb);
                }
                k += 2;
            }
        }
        trsm_two(
            Side::Left,
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::Unit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
        let mut i = 1;
        while i <= n {
            if ipiv[i - 1] > 0 {
                scale_row(b, i, ra(a, i, i));
            } else {
                let akm1k = work[i - 1];
                let akm1 = ra(a, i, i).fortran_div(cj(akm1k));
                let ak = ra(a, i + 1, i + 1).fortran_div(akm1k);
                let denom = akm1 * ak - one;
                for j in 0..nrhs {
                    let (i1, i2) = ((i - 1) + j * ldb, i + j * ldb);
                    let bkm1 = b[i1].fortran_div(cj(akm1k));
                    let bk = b[i2].fortran_div(akm1k);
                    b[i1] = (ak * bkm1 - bk).fortran_div(denom);
                    b[i2] = (akm1 * bk - bkm1).fortran_div(denom);
                }
                i += 1;
            }
            i += 1;
        }
        trsm_two(
            Side::Left,
            Uplo::Lower,
            ct,
            Diag::Unit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
        let mut k = n;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                let kp = ipiv[k - 1] as usize;
                if kp != k {
                    swap_b(b, k, kp, nrhs, ldb);
                }
                k -= 1;
            } else {
                let kp = (-ipiv[k - 1]) as usize;
                if k > 1 && kp as i32 == -ipiv[k - 2] {
                    swap_b(b, k, kp, nrhs, ldb);
                }
                k = k.saturating_sub(2);
            }
        }
    }
    syconv(uplo, false, n, a, lda, ipiv, work);
}
