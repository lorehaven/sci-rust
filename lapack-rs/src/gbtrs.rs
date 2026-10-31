//! Solves a general band system with the LU factors from `gbtrf`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbtrs` solves `A·X = B`, `Aᵀ·X = B` or `Aᴴ·X = B` with the factorization
//! `A = P·L·U` from [`crate::gbtrf`].
//!
//! # Arguments
//! - `trans`, `n`, `kl`, `ku`, `nrhs`: The system.
//! - `ab`, `ldab`, `ipiv`: The band factors and pivots.
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (2), `kl` (3), `ku` (4), `nrhs` (5), `ldab` (7) and `ldb`
//! (10).

#![allow(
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

use crate::blas::gemv::gemv;
use crate::blas::ger::ger;
use crate::blas::tbsv::tbsv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vector, vget, vput};
use crate::options::{Diag, Trans, Uplo};

pub(crate) fn check(
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ldab: i32,
    ldb: i32,
    pos: i32,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(pos, "N must be non-negative"));
    } else if kl < 0 {
        return Err(LapackError::invalid_argument(
            pos + 1,
            "KL must be non-negative",
        ));
    } else if ku < 0 {
        return Err(LapackError::invalid_argument(
            pos + 2,
            "KU must be non-negative",
        ));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            pos + 3,
            "NRHS must be non-negative",
        ));
    } else if ldab < 2 * kl + ku + 1 {
        return Err(LapackError::invalid_argument(
            pos + 5,
            "LDAB must be at least 2*KL + KU + 1",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            pos + 8,
            "LDB must be at least max(1, N)",
        ));
    }
    Ok(())
}

macro_rules! gbtrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $complex:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, kl: i32, ku: i32, nrhs: i32, ab: &FortranArray<$t>, ldab: i32,
            ipiv: &FortranArray<i32>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<()> {
            check(n, kl, ku, nrhs, ldab, ldb, 2)?;
            gbtrs($complex, trans, n, kl, ku, nrhs, ab.get_data(), ldab, ipiv.get_data(), b.get_data_mut(), ldb);
            Ok(())
        }
    };
}

gbtrs_wrapper!(
    /// Real Single Precision implementation of gbtrs
    sgbtrs,
    f32,
    false
);
gbtrs_wrapper!(
    /// Real Double Precision implementation of gbtrs
    dgbtrs,
    f64,
    false
);
gbtrs_wrapper!(
    /// Complex Single Precision implementation of gbtrs
    cgbtrs,
    Complex<f32>,
    true
);
gbtrs_wrapper!(
    /// Complex Double Precision implementation of gbtrs
    zgbtrs,
    Complex<f64>,
    true
);

/// The solve (kernel shared with the drivers).
pub(crate) fn gbtrs<T: Scalar + Number>(
    complex: bool,
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &[T],
    ldab: i32,
    ipiv: &[i32],
    b: &mut [T],
    ldb: i32,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let (nu, klu, rh, ldbu, ldabu) = (
        n as usize,
        kl as usize,
        nrhs as usize,
        ldb as usize,
        ldab as usize,
    );
    let kd = (ku + kl + 1) as usize;
    let lnoti = kl > 0;
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let am = FortranArray::new(ab, &[ldabu, (ab.len() / ldabu).max(1)]);
    let solve = |tr: Trans, b: &mut [T]| {
        for i in 0..rh {
            let mut x = vector(&b[i * ldbu..i * ldbu + nu]);
            let _ = tbsv(
                Uplo::Upper,
                tr,
                Diag::NonUnit,
                n,
                kl + ku,
                &am,
                ldab,
                &mut x,
                1,
            );
            b[i * ldbu..i * ldbu + nu].copy_from_slice(&x.get_data()[..nu]);
        }
    };
    let swap_rows = |b: &mut [T], l: usize, j: usize| {
        for c in 0..rh {
            b.swap((l - 1) + c * ldbu, (j - 1) + c * ldbu);
        }
    };
    if trans == Trans::NoTranspose {
        if lnoti {
            for j in 1..nu {
                let lm = klu.min(nu - j);
                let l = ipiv[j - 1] as usize;
                if l != j {
                    swap_rows(b, l, j);
                }
                let x = vector(&ab[(kd) + (j - 1) * ldabu..(kd) + (j - 1) * ldabu + lm]);
                let y = vget(b, j - 1, ldbu, rh);
                let mut a = block(b, j, ldbu, lm, rh);
                let _ = ger(
                    false,
                    lm as i32,
                    nrhs,
                    mone,
                    &x,
                    1,
                    &y,
                    1,
                    &mut a,
                    lm.max(1) as i32,
                );
                put_block(b, j, ldbu, lm, rh, &a);
            }
        }
        solve(Trans::NoTranspose, b);
    } else {
        let tr = if complex && trans == Trans::ConjugateTranspose {
            Trans::ConjugateTranspose
        } else {
            Trans::Transpose
        };
        solve(tr, b);
        if lnoti {
            for j in (1..nu).rev() {
                let lm = klu.min(nu - j);
                let conj = tr == Trans::ConjugateTranspose;
                let mut y = vget(b, j - 1, ldbu, rh);
                if conj {
                    for v in y.get_data_mut().iter_mut().take(rh) {
                        *v = v.conjugate();
                    }
                }
                let a = block(b, j, ldbu, lm, rh);
                let x = vector(&ab[(kd) + (j - 1) * ldabu..(kd) + (j - 1) * ldabu + lm]);
                let _ = gemv(
                    tr,
                    lm as i32,
                    nrhs,
                    mone,
                    &a,
                    lm.max(1) as i32,
                    &x,
                    1,
                    T::one(),
                    &mut y,
                    1,
                );
                if conj {
                    for v in y.get_data_mut().iter_mut().take(rh) {
                        *v = v.conjugate();
                    }
                }
                vput(b, j - 1, ldbu, rh, &y);
                let l = ipiv[j - 1] as usize;
                if l != j {
                    swap_rows(b, l, j);
                }
            }
        }
    }
}
