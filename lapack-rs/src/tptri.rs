//! Inverse and solve for a packed triangular matrix (`tptri`, `tptrs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tptri` inverts a packed triangular matrix in place; `tptrs` solves
//! `op(A)·X = B` for a packed triangular `A`. Both stop with a positive
//! `info` when a diagonal entry is exactly zero.
//!
//! # Arguments
//! - `uplo`, `diag`, `n`, `ap`: The packed triangle.
//! - `trans`, `nrhs`, `b`, `ldb` (`tptrs`): The system and right hand sides.
//!
//! # Errors
//! `tptri` validates `n` (3); `tptrs` validates `n` (4), `nrhs` (5) and
//! `ldb` (8).
//!
//! # Returns
//! `Ok(0)` on success, `Ok(i)` if `A(i, i)` is exactly zero.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_late_init,
    clippy::branches_sharing_code
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::packed::{plen, scal_t, tpmv_s, tpsv_x};
use crate::options::{Diag, Trans, Uplo};

fn neg<T: Scalar + Number>(x: T) -> T {
    x.scale_real(-<T::Real as num_core::One>::one())
}

/// The packed triangular inverse kernel.
pub(crate) fn tptri_kernel<T: Scalar + Number>(
    uplo: Uplo,
    diag: Diag,
    n: usize,
    ap: &mut [T],
) -> i32 {
    let (zero, one) = (T::zero(), T::one());
    let upper = uplo == Uplo::Upper;
    let nounit = diag == Diag::NonUnit;
    if nounit {
        if upper {
            let mut jj = 0;
            for info in 1..=n {
                jj += info;
                if ap[jj - 1] == zero {
                    return info as i32;
                }
            }
        } else {
            let mut jj = 1;
            for info in 1..=n {
                if ap[jj - 1] == zero {
                    return info as i32;
                }
                jj += n - info + 1;
            }
        }
    }
    if upper {
        let mut jc = 1;
        for j in 1..=n {
            let ajj;
            if nounit {
                ap[jc + j - 2] = one.fortran_div(ap[jc + j - 2]);
                ajj = neg(ap[jc + j - 2]);
            } else {
                ajj = neg(one);
            }
            // DTPMV('Upper', 'No transpose', DIAG, J-1, AP, AP(JC), 1)
            if j > 1 {
                let a = ap[..plen(j - 1)].to_vec();
                let mut buf = a;
                let xo = buf.len();
                buf.extend_from_slice(&ap[jc - 1..jc - 1 + j - 1]);
                tpmv_s(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    diag,
                    j - 1,
                    &mut buf,
                    0,
                    xo,
                );
                ap[jc - 1..jc - 1 + j - 1].copy_from_slice(&buf[xo..xo + j - 1]);
            }
            scal_t(ap, jc - 1, j - 1, ajj);
            jc += j;
        }
    } else {
        let mut jc = (n * (n + 1) / 2) as isize;
        let mut jclast = 0usize;
        for j in (1..=n).rev() {
            let jcu = jc as usize;
            let ajj;
            if nounit {
                ap[jcu - 1] = one.fortran_div(ap[jcu - 1]);
                ajj = neg(ap[jcu - 1]);
            } else {
                ajj = neg(one);
            }
            if j < n {
                let mut buf = ap[jclast - 1..jclast - 1 + plen(n - j)].to_vec();
                let xo = buf.len();
                buf.extend_from_slice(&ap[jcu..jcu + n - j]);
                tpmv_s(
                    Uplo::Lower,
                    Trans::NoTranspose,
                    diag,
                    n - j,
                    &mut buf,
                    0,
                    xo,
                );
                ap[jcu..jcu + n - j].copy_from_slice(&buf[xo..xo + n - j]);
                scal_t(ap, jcu, n - j, ajj);
            }
            jclast = jcu;
            jc = jc - n as isize + j as isize - 2;
        }
    }
    0
}

/// The packed triangular solve kernel.
pub(crate) fn tptrs_kernel<T: Scalar + Number>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    nrhs: usize,
    ap: &[T],
    b: &mut [T],
    ldb: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if diag == Diag::NonUnit {
        if uplo == Uplo::Upper {
            let mut jc = 1;
            for info in 1..=n {
                if ap[jc + info - 2] == T::zero() {
                    return info as i32;
                }
                jc += info;
            }
        } else {
            let mut jc = 1;
            for info in 1..=n {
                if ap[jc - 1] == T::zero() {
                    return info as i32;
                }
                jc += n - info + 1;
            }
        }
    }
    for j in 0..nrhs {
        tpsv_x(uplo, trans, diag, n, ap, 0, b, j * ldb, 1);
    }
    0
}

macro_rules! tptri_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, diag: Diag, n: i32, ap: &mut FortranArray<$t>) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            }
            Ok(tptri_kernel(uplo, diag, n as usize, ap.get_data_mut()))
        }
    };
}

tptri_wrapper!(
    /// Real Single Precision implementation of tptri
    stptri,
    f32
);
tptri_wrapper!(
    /// Real Double Precision implementation of tptri
    dtptri,
    f64
);
tptri_wrapper!(
    /// Complex Single Precision implementation of tptri
    ctptri,
    Complex<f32>
);
tptri_wrapper!(
    /// Complex Double Precision implementation of tptri
    ztptri,
    Complex<f64>
);

macro_rules! tptrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, nrhs: i32, ap: &FortranArray<$t>,
            b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(4, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(5, "NRHS must be non-negative"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(8, "LDB must be at least max(1, N)"));
            }
            Ok(tptrs_kernel(uplo, trans, diag, n as usize, nrhs as usize, ap.get_data(), b.get_data_mut(), ldb as usize))
        }
    };
}

tptrs_wrapper!(
    /// Real Single Precision implementation of tptrs
    stptrs,
    f32
);
tptrs_wrapper!(
    /// Real Double Precision implementation of tptrs
    dtptrs,
    f64
);
tptrs_wrapper!(
    /// Complex Single Precision implementation of tptrs
    ctptrs,
    Complex<f32>
);
tptrs_wrapper!(
    /// Complex Double Precision implementation of tptrs
    ztptrs,
    Complex<f64>
);
