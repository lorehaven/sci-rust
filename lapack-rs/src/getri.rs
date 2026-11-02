//! Computes the inverse of a matrix from its LU factorization (`sgetri`,
//! `dgetri`, `cgetri`, `zgetri`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `getri` forms `inv(A)` from `A = P·L·U` ([`crate::getrf`]): it inverts `U`
//! with [`crate::trtri`] and solves `inv(A)·L = inv(U)`.
//!
//! # Arguments
//! - `n`, `a`, `lda`, `ipiv`: The order, the factors (overwritten by
//!   `inv(A)`) and the pivots.
//! - `work`: Workspace; its length is `LWORK` (at least `n`, optimally
//!   `n·nb`); on exit `work(1)` holds the workspace used.
//!
//! # Errors
//! Validates `n` (1), `lda` (3) and the workspace length (6).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `U(k,k)` is zero (not invertible).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::needless_late_init
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, vector};
use crate::helpers::lu::trsm_two;
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::trtri::trtri;

macro_rules! getri_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $nm:expr, $trnm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>, work: &mut FortranArray<$t>) -> Result<i32> {
            getri(n, a.get_data_mut(), lda, ipiv.get_data(), work.get_data_mut(), $nm, $trnm)
        }
    };
}

getri_wrapper!(
    /// Real Single Precision implementation of getri
    sgetri,
    f32,
    "SGETRI",
    "STRTRI"
);
getri_wrapper!(
    /// Real Double Precision implementation of getri
    dgetri,
    f64,
    "DGETRI",
    "DTRTRI"
);
getri_wrapper!(
    /// Complex Single Precision implementation of getri
    cgetri,
    Complex<f32>,
    "CGETRI",
    "CTRTRI"
);
getri_wrapper!(
    /// Complex Double Precision implementation of getri
    zgetri,
    Complex<f64>,
    "ZGETRI",
    "ZTRTRI"
);

pub(crate) fn getri<T: Scalar + Number>(
    n: i32,
    a: &mut [T],
    lda: i32,
    ipiv: &[i32],
    work: &mut [T],
    name: &str,
    trname: &str,
) -> Result<i32> {
    let lwork = work.len() as i32;
    let mut nb = ilaenv(1, name, " ", n, -1, -1, -1);
    let lwkopt = 1.max(n * nb);
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            3,
            "LDA must be at least max(1, N)",
        ));
    }
    if lwork < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "WORK must hold at least max(1, N) entries",
        ));
    }
    work[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    if n == 0 {
        return Ok(0);
    }
    let info = trtri(Uplo::Upper, Diag::NonUnit, n, a, lda, trname)?;
    if info > 0 {
        return Ok(info);
    }
    let (nu, ld) = (n as usize, lda as usize);
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ld;
    let (zero, one) = (T::zero(), T::one());
    let mone = one.scale_real(-<T::Real as num_core::One>::one());
    let mut nbmin = 2;
    let ldwork = nu;
    let iws;
    if nb > 1 && nb < n {
        iws = 1.max(ldwork as i32 * nb);
        if lwork < iws {
            nb = lwork / ldwork as i32;
            nbmin = 2.max(ilaenv(2, name, " ", n, -1, -1, -1));
        }
    } else {
        iws = n;
    }
    if nb < nbmin || nb >= n {
        for j in (1..=nu).rev() {
            for i in (j + 1)..=nu {
                work[i - 1] = a[ix(i, j)];
                a[ix(i, j)] = zero;
            }
            if j < nu {
                // A(1:n, j) -= A(1:n, j+1:n) * WORK(j+1:n)
                let am = block(a, ix(1, j + 1), ld, nu, nu - j);
                let xv = vector(&work[j..nu]);
                let mut yv = vector(&a[ix(1, j)..ix(1, j) + nu]);
                let _ = crate::blas::gemv::gemv(
                    Trans::NoTranspose,
                    n,
                    (nu - j) as i32,
                    mone,
                    &am,
                    n.max(1),
                    &xv,
                    1,
                    one,
                    &mut yv,
                    1,
                );
                a[ix(1, j)..ix(1, j) + nu].copy_from_slice(&yv.get_data()[..nu]);
            }
        }
    } else {
        let nb = nb as usize;
        let nn = ((nu - 1) / nb) * nb + 1;
        let mut j = nn as i64;
        while j >= 1 {
            let ju = j as usize;
            let jb = nb.min(nu - ju + 1);
            for jj in ju..ju + jb {
                for i in (jj + 1)..=nu {
                    work[(i - 1) + (jj - ju) * ldwork] = a[ix(i, jj)];
                    a[ix(i, jj)] = zero;
                }
            }
            if ju + jb <= nu {
                let nc = nu - ju - jb + 1;
                // `C` is columns `ju..ju+jb`, `A` the columns after: two disjoint halves.
                let (left, right) = a.split_at_mut(ix(1, ju + jb));
                let am = MatRef::new(right, ld, nu, nc);
                let wm = MatRef::new(&work[ju + jb - 1..], ldwork, nc, jb);
                let mut cm = MatMut::new(&mut left[ix(1, ju)..], ld, nu, jb);
                let _ = crate::blas::gemm::gemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    n,
                    jb as i32,
                    nc as i32,
                    mone,
                    &am,
                    ld as i32,
                    &wm,
                    ldwork as i32,
                    one,
                    &mut cm,
                    ld as i32,
                );
            }
            trsm_two(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                nu,
                jb,
                one,
                &*work,
                ju - 1,
                ldwork,
                a,
                ix(1, ju),
                ld,
            );
            j -= nb as i64;
        }
    }
    for j in (1..nu).rev() {
        let jp = ipiv[j - 1] as usize;
        if jp != j {
            for r in 0..nu {
                a.swap(ix(r + 1, j), ix(r + 1, jp));
            }
        }
    }
    work[0] = T::from_real(<T::Real as num_core::NumCast>::from(iws).unwrap());
    Ok(0)
}
