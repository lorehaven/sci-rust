//! Solves overdetermined or underdetermined linear systems using a QR or LQ
//! factorization (`sgels`, `dgels`, `cgels`, `zgels`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gels` solves `min ‖A·X − B‖` (or the minimum norm solution of
//! `A·X = B`) for a full rank `m`-by-`n` matrix `A`, or the same for `Aᵀ`
//! (`Aᴴ`), using a QR factorization when `m >= n` and an LQ factorization
//! otherwise.
//!
//! # Arguments
//! - `trans`: `NoTranspose`, or `Transpose` (real) / `ConjugateTranspose`
//!   (complex).
//! - `m`, `n`, `nrhs`, `a`, `lda`, `b`, `ldb`: The problem; `ldb >= max(m, n)`.
//! - `work`: Workspace; its length is `LWORK`, at least
//!   `max(1, min(m,n) + max(min(m,n), nrhs))`; `work(1)` returns the optimal
//!   size.
//!
//! # Errors
//! Validates `trans` (1), `m` (2), `n` (3), `nrhs` (4), `lda` (6), `ldb` (8)
//! and `work` (10).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if the `k`-th diagonal of the triangular
//! factor is zero (`A` is not of full rank).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::needless_late_init,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use fortran_array::prelude::*;
use num_core::Float;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::{Jsv, laset};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::trtrs::trtrs_kernel;

macro_rules! gels_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $pfx:expr, $mq:expr, $mq_t:expr, $mq_n:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, m: i32, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            gels($pfx, $mq, $mq_t, $mq_n, trans, m, n, nrhs, a.get_data_mut(), lda, b.get_data_mut(), ldb, work.get_data_mut())
        }
    };
}

gels_wrapper!(
    /// Real Single Precision implementation of gels
    sgels,
    f32,
    'S',
    "SORMQR",
    "SORMLQ",
    false
);
gels_wrapper!(
    /// Real Double Precision implementation of gels
    dgels,
    f64,
    'D',
    "DORMQR",
    "DORMLQ",
    false
);
gels_wrapper!(
    /// Complex Single Precision implementation of gels
    cgels,
    Complex<f32>,
    'C',
    "CUNMQR",
    "CUNMLQ",
    true
);
gels_wrapper!(
    /// Complex Double Precision implementation of gels
    zgels,
    Complex<f64>,
    'Z',
    "ZUNMQR",
    "ZUNMLQ",
    true
);

/// `DLANGE('M', ...)` on a `m x n` block.
pub(crate) fn lange_max<T: Scalar + Number>(m: usize, n: usize, a: &[T], lda: usize) -> T::Real {
    let mut value = <T::Real as num_core::Zero>::zero();
    for j in 0..n {
        for i in 0..m {
            let t = a[i + j * lda].modulus();
            if value < t || t.is_nan() {
                value = t;
            }
        }
    }
    value
}

fn gels<T>(
    pfx: char,
    ormqr_name: &str,
    ormlq_name: &str,
    complex: bool,
    trans: Trans,
    m: i32,
    n: i32,
    nrhs: i32,
    a: &mut [T],
    lda: i32,
    b: &mut [T],
    ldb: i32,
    work: &mut [T],
) -> Result<i32>
where
    T: Jsv + Scalar,
    T::Real: Ops,
{
    let lwork = work.len() as i32;
    let mn = m.min(n);
    let ok_trans = trans == Trans::NoTranspose
        || trans
            == if complex {
                Trans::ConjugateTranspose
            } else {
                Trans::Transpose
            };
    if !ok_trans {
        return Err(LapackError::invalid_argument(
            1,
            "TRANS must be N or T (C for complex)",
        ));
    } else if m < 0 {
        return Err(LapackError::invalid_argument(2, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            4,
            "NRHS must be non-negative",
        ));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, M)",
        ));
    } else if ldb < 1.max(m).max(n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDB must be at least max(1, M, N)",
        ));
    }
    let tpsd = trans != Trans::NoTranspose;
    // Optimal workspace.
    let mut nb;
    if m >= n {
        nb = ilaenv(1, &format!("{pfx}GEQRF"), " ", m, n, -1, -1);
        let o = if tpsd {
            "LN"
        } else if complex {
            "LC"
        } else {
            "LT"
        };
        nb = nb.max(ilaenv(1, ormqr_name, o, m, nrhs, n, -1));
    } else {
        nb = ilaenv(1, &format!("{pfx}GELQF"), " ", m, n, -1, -1);
        let o = if tpsd {
            if complex { "LC" } else { "LT" }
        } else {
            "LN"
        };
        nb = nb.max(ilaenv(1, ormlq_name, o, n, nrhs, m, -1));
    }
    let wsize = 1.max(mn + mn.max(nrhs) * nb);
    let wsize_t = T::from_real(<T::Real as num_core::NumCast>::from(wsize).unwrap());
    if lwork < 1.max(mn + mn.max(nrhs)) {
        work[0] = wsize_t;
        return Err(LapackError::invalid_argument(10, "WORK is too short"));
    }
    work[0] = wsize_t;
    let (mu, nu, rh, ld, ldbu) = (
        m as usize,
        n as usize,
        nrhs as usize,
        lda as usize,
        ldb as usize,
    );
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let (tzero, mnu) = (T::zero(), mn as usize);
    if m.min(n).min(nrhs) == 0 {
        laset('A', mu.max(nu), rh, tzero, tzero, b, 0, ldbu);
        return Ok(0);
    }
    let smlnum = <T::Real as Ops>::safe_min() / (<T::Real as Ops>::eps() * (one + one));
    let bignum = one / smlnum;
    let anrm = lange_max(mu, nu, a, ld);
    let mut iascl = 0;
    if anrm > zero && anrm < smlnum {
        T::lascl_general(anrm, smlnum, m, n, a, lda)?;
        iascl = 1;
    } else if anrm > bignum {
        T::lascl_general(anrm, bignum, m, n, a, lda)?;
        iascl = 2;
    } else if anrm == zero {
        laset('A', mu.max(nu), rh, tzero, tzero, b, 0, ldbu);
        work[0] = wsize_t;
        return Ok(0);
    }
    let brow = if tpsd { nu } else { mu };
    let bnrm = lange_max(brow, rh, b, ldbu);
    let mut ibscl = 0;
    if bnrm > zero && bnrm < smlnum {
        T::lascl_general(bnrm, smlnum, brow as i32, nrhs, b, ldb)?;
        ibscl = 1;
    } else if bnrm > bignum {
        T::lascl_general(bnrm, bignum, brow as i32, nrhs, b, ldb)?;
        ibscl = 2;
    }
    let ht = if complex {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let scllen;
    if m >= n {
        {
            let (tau, wk) = work.split_at_mut(mnu);
            T::geqrf(m, n, a, lda, tau, wk)?;
        }
        let tau: Vec<T> = work[..mnu].to_vec();
        if !tpsd {
            T::ormqr(
                Side::Left,
                ht,
                m,
                nrhs,
                n,
                a,
                lda,
                &tau,
                b,
                ldb,
                &mut work[mnu..],
            )?;
            let info = trtrs_kernel(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                nu,
                rh,
                a,
                ld,
                b,
                ldbu,
            );
            if info > 0 {
                return Ok(info);
            }
            scllen = nu;
        } else {
            let info = trtrs_kernel(Uplo::Upper, ht, Diag::NonUnit, nu, rh, a, ld, b, ldbu);
            if info > 0 {
                return Ok(info);
            }
            for j in 0..rh {
                for i in nu..mu {
                    b[i + j * ldbu] = tzero;
                }
            }
            T::ormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                nrhs,
                n,
                a,
                lda,
                &tau,
                b,
                ldb,
                &mut work[mnu..],
            )?;
            scllen = mu;
        }
    } else {
        {
            let (tau, wk) = work.split_at_mut(mnu);
            T::gelqf(m, n, a, lda, tau, wk)?;
        }
        let tau: Vec<T> = work[..mnu].to_vec();
        if !tpsd {
            let info = trtrs_kernel(
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                mu,
                rh,
                a,
                ld,
                b,
                ldbu,
            );
            if info > 0 {
                return Ok(info);
            }
            for j in 0..rh {
                for i in mu..nu {
                    b[i + j * ldbu] = tzero;
                }
            }
            T::ormlq(
                Side::Left,
                ht,
                n,
                nrhs,
                m,
                a,
                lda,
                &tau,
                b,
                ldb,
                &mut work[mnu..],
            )?;
            scllen = nu;
        } else {
            T::ormlq(
                Side::Left,
                Trans::NoTranspose,
                n,
                nrhs,
                m,
                a,
                lda,
                &tau,
                b,
                ldb,
                &mut work[mnu..],
            )?;
            let info = trtrs_kernel(Uplo::Lower, ht, Diag::NonUnit, mu, rh, a, ld, b, ldbu);
            if info > 0 {
                return Ok(info);
            }
            scllen = mu;
        }
    }
    let sl = scllen as i32;
    if iascl == ibscl && iascl != 0 {
        // both were scaled the same way: undo it in one step
        T::lascl_general(anrm, bnrm, sl, nrhs, b, ldb)?;
    } else {
        match iascl {
            1 => T::lascl_general(anrm, smlnum, sl, nrhs, b, ldb)?,
            2 => T::lascl_general(anrm, bignum, sl, nrhs, b, ldb)?,
            _ => {}
        }
        match ibscl {
            1 => T::lascl_general(smlnum, bnrm, sl, nrhs, b, ldb)?,
            2 => T::lascl_general(bignum, bnrm, sl, nrhs, b, ldb)?,
            _ => {}
        }
    }
    work[0] = wsize_t;
    Ok(0)
}
