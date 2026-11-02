//! Reduces a symmetric-definite generalized eigenproblem to standard form
//! (unblocked).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sygs2` reduces a real symmetric-definite (complex Hermitian-definite)
//! generalized eigenproblem to standard form, using the Cholesky factor of
//! `B` computed by [`crate::potrf`]:
//!
//! - `itype = 1`: `A*x = λ*B*x`, `A := inv(Uᴴ)*A*inv(U)` or `inv(L)*A*inv(Lᴴ)`;
//! - `itype = 2` or `3`: `A*B*x = λ*x` / `B*A*x = λ*x`,
//!   `A := U*A*Uᴴ` or `Lᴴ*A*L`.
//!
//! The real forms are `ssygs2`/`dsygs2`; the complex ones `chegs2`/`zhegs2`.
//!
//! # Arguments
//! - `itype`: The problem type, 1, 2 or 3.
//! - `uplo`: Which triangle of `A` and of the factor in `B` is stored.
//! - `n`: The order of `A` and `B`.
//! - `a`, `lda`: `[in,out]` the symmetric/Hermitian matrix; overwritten by
//!   the reduced matrix (same triangle).
//! - `b`, `ldb`: The triangular factor from the Cholesky factorization of `B`.
//!
//! # Errors
//! Validates `itype` (1), `n` (3), `lda` (5) and `ldb` (7).

#![allow(
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::explicit_counter_loop,
    clippy::missing_const_for_fn,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_ref_mut,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fortran_array::prelude::*;

use crate::blas::axpy::axpy_loop;
use crate::blas::syr2::syr2;
use crate::blas::trmv::trmv;
use crate::blas::trsv::trsv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::options::{Diag, Trans, Uplo};

macro_rules! sygs2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
        ) -> Result<()> {
            check(itype, n, lda, ldb)?;
            sygs2_slices(
                itype,
                uplo == Uplo::Upper,
                n as usize,
                a.get_data_mut(),
                0,
                lda as usize,
                b.get_data(),
                0,
                ldb as usize,
                $herm,
            );
            Ok(())
        }
    };
}

sygs2_wrapper!(
    /// Real Single Precision implementation of sygs2
    ssygs2,
    f32,
    false
);
sygs2_wrapper!(
    /// Real Double Precision implementation of sygs2
    dsygs2,
    f64,
    false
);
sygs2_wrapper!(
    /// Complex Single Precision implementation of hegs2
    chegs2,
    num_core::complex::Complex<f32>,
    true
);
sygs2_wrapper!(
    /// Complex Double Precision implementation of hegs2
    zhegs2,
    num_core::complex::Complex<f64>,
    true
);

/// Shared argument checks of `sygs2` and `sygst`.
pub(crate) fn check(itype: i32, n: i32, lda: i32, ldb: i32) -> Result<()> {
    if !(1..=3).contains(&itype) {
        return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDB must be at least max(1, N)",
        ));
    }
    Ok(())
}

fn conj_all<T: Scalar + Number>(v: &mut FortranArray<T>) {
    for x in v.get_data_mut() {
        *x = x.conjugate();
    }
}

/// The kernel on sub-matrices of `a` and `b` starting at `aoff` / `boff`.
///
/// Conjugation of a real value is the identity, so the real and complex
/// reference routines (which differ only in their `ZLACGV` calls) share this
/// body; `herm` selects the Hermitian rank-2 update.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub(crate) fn sygs2_slices<T: Scalar + Number + core::ops::Neg<Output = T>>(
    itype: i32,
    upper: bool,
    n: usize,
    a: &mut [T],
    aoff: usize,
    lda: usize,
    b: &[T],
    boff: usize,
    ldb: usize,
    herm: bool,
) {
    let half = <T::Real as num_core::NumCast>::from(0.5).expect("0.5 is representable");
    let one = T::one();
    let uplo = if upper { Uplo::Upper } else { Uplo::Lower };
    for k in 0..n {
        let akk = a[aoff + k * lda + k].real_part();
        let bkk = b[boff + k * ldb + k].real_part();
        let m = n - k - 1; // N-K
        if itype == 1 {
            let akk = akk / (bkk * bkk);
            a[aoff + k * lda + k] = T::from_real(akk);
            if k + 1 < n {
                let (xoff, xinc, boffv, binc) = if upper {
                    (aoff + (k + 1) * lda + k, lda, boff + (k + 1) * ldb + k, ldb)
                } else {
                    (aoff + k * lda + k + 1, 1, boff + k * ldb + k + 1, 1)
                };
                let mut x = vget(a, xoff, xinc, m);
                for v in x.get_data_mut() {
                    *v = v.scale_real(<T::Real as num_core::One>::one() / bkk);
                }
                let ct = T::from_real(-(half * akk));
                let mut y = vget(b, boffv, binc, m);
                if upper {
                    conj_all(&mut x);
                    conj_all(&mut y);
                }
                axpy_loop(ct, y.get_data(), x.get_data_mut());
                let a22off = aoff + (k + 1) * lda + k + 1;
                {
                    let mut a22 = MatMut::new(&mut a[a22off..], lda, m, m);
                    syr2(
                        herm, uplo, m as i32, -one, &x, 1, &y, 1, &mut a22, lda as i32,
                    )
                    .expect("valid dimensions");
                }
                axpy_loop(ct, y.get_data(), x.get_data_mut());
                let b22 = MatRef::new(&b[boff + (k + 1) * ldb + k + 1..], ldb, m, m);
                if upper {
                    conj_all(&mut y);
                    trsv(
                        uplo,
                        Trans::ConjugateTranspose,
                        Diag::NonUnit,
                        m as i32,
                        &b22,
                        ldb as i32,
                        &mut x,
                        1,
                    )
                    .expect("valid dimensions");
                    conj_all(&mut x);
                } else {
                    trsv(
                        uplo,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        m as i32,
                        &b22,
                        ldb as i32,
                        &mut x,
                        1,
                    )
                    .expect("valid dimensions");
                }
                vput(a, xoff, xinc, m, &x);
            }
        } else {
            // K-1 in Fortran = k here.
            let ct = T::from_real(half * akk);
            let bkk2 = bkk * bkk;
            if upper {
                let xoff = aoff + k * lda;
                let mut x = vget(a, xoff, 1, k);
                let bt = MatRef::new(&b[boff..], ldb, k, k);
                trmv(
                    uplo,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    k as i32,
                    &bt,
                    ldb as i32,
                    &mut x,
                    1,
                )
                .expect("valid dimensions");
                let y = vget(b, boff + k * ldb, 1, k);
                axpy_loop(ct, y.get_data(), x.get_data_mut());
                {
                    let mut a11 = MatMut::new(&mut a[aoff..], lda, k, k);
                    syr2(
                        herm, uplo, k as i32, one, &x, 1, &y, 1, &mut a11, lda as i32,
                    )
                    .expect("valid dimensions");
                }
                axpy_loop(ct, y.get_data(), x.get_data_mut());
                for v in x.get_data_mut() {
                    *v = v.scale_real(bkk);
                }
                vput(a, xoff, 1, k, &x);
            } else {
                let xoff = aoff + k;
                let mut x = vget(a, xoff, lda, k);
                conj_all(&mut x);
                let bt = MatRef::new(&b[boff..], ldb, k, k);
                trmv(
                    uplo,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    k as i32,
                    &bt,
                    ldb as i32,
                    &mut x,
                    1,
                )
                .expect("valid dimensions");
                let mut y = vget(b, boff + k, ldb, k);
                conj_all(&mut y);
                axpy_loop(ct, y.get_data(), x.get_data_mut());
                {
                    let mut a11 = MatMut::new(&mut a[aoff..], lda, k, k);
                    syr2(
                        herm, uplo, k as i32, one, &x, 1, &y, 1, &mut a11, lda as i32,
                    )
                    .expect("valid dimensions");
                }
                axpy_loop(ct, y.get_data(), x.get_data_mut());
                for v in x.get_data_mut() {
                    *v = v.scale_real(bkk);
                }
                conj_all(&mut x);
                vput(a, xoff, lda, k, &x);
            }
            a[aoff + k * lda + k] = T::from_real(akk * bkk2);
        }
    }
}
