//! Least squares / minimum norm solver using tall-skinny QR or short-wide LQ
//! (`getsls`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `getsls` solves `min ‖A·X − B‖` (or the minimum norm solution of
//! `A·X = B`) for a full rank `m`-by-`n` matrix `A`, or the same for `Aᵀ`
//! (`Aᴴ`), using [`crate::geqr`] / [`crate::gelq`] and their `Q` applications.
//!
//! # Arguments
//! - `trans`: `NoTranspose`, or `Transpose` (real) / `ConjugateTranspose`
//!   (complex).
//! - `m`, `n`, `nrhs`, `a`, `lda`, `b`, `ldb`: The problem; `ldb >= max(m, n)`.
//! - `work`: Workspace; its length is `LWORK`. `work(1)` returns the optimal
//!   size, the minimal size is `tsize + lwork` of the minimal queries.
//!
//! # Errors
//! Validates `trans` (1), `m` (2), `n` (3), `nrhs` (4), `lda` (6), `ldb` (8)
//! and `work` (10).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if the `k`-th diagonal of the triangular
//! factor is zero (`A` is not of full rank).

#![allow(
    clippy::cast_lossless,
    clippy::type_complexity,
    clippy::items_after_statements,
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
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gels::lange_max;
use crate::geqr::{
    Sizes, cgelq, cgemlq, cgemqr, cgeqr, dgelq, dgemlq, dgemqr, dgeqr, lq_sizes, qr_sizes, sgelq,
    sgemlq, sgemqr, sgeqr, zgelq, zgemlq, zgemqr, zgeqr,
};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::{Jsv, laset};
use crate::options::{Diag, Side, Trans, Uplo};
use crate::trtrs::trtrs_kernel;

type Factor<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;
type Apply<T> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

/// The four kernels `getsls` dispatches to.
struct Kernels<T: Number> {
    prec: char,
    geqr: Factor<T>,
    gemqr: Apply<T>,
    gelq: Factor<T>,
    gemlq: Apply<T>,
}

macro_rules! getsls_wrapper {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $prec:expr, $complex:expr, $geqr:ident, $gemqr:ident,
     $gelq:ident, $gemlq:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, m: i32, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let k = Kernels { prec: $prec, geqr: $geqr, gemqr: $gemqr, gelq: $gelq, gemlq: $gemlq };
            getsls($complex, &k, trans, m, n, nrhs, a, lda, b, ldb, work)
        }

        /// Optimal and minimal `LWORK` (the reference's `-1` and `-2` queries).
        #[must_use]
        pub fn $ws(m: i32, n: i32, nrhs: i32) -> (i32, i32) {
            if m.min(n).min(nrhs) <= 0 {
                return (1, 1);
            }
            let k = Kernels { prec: $prec, geqr: $geqr, gemqr: $gemqr, gelq: $gelq, gemlq: $gemlq };
            let (o, mn, _) = wsizes(&k, m, n, nrhs);
            (o, mn)
        }
    };
}

getsls_wrapper!(
    /// Real Single Precision implementation of getsls
    sgetsls,
    sgetsls_work_size,
    f32,
    'S',
    false,
    sgeqr,
    sgemqr,
    sgelq,
    sgemlq
);
getsls_wrapper!(
    /// Real Double Precision implementation of getsls
    dgetsls,
    dgetsls_work_size,
    f64,
    'D',
    false,
    dgeqr,
    dgemqr,
    dgelq,
    dgemlq
);
getsls_wrapper!(
    /// Complex Single Precision implementation of getsls
    cgetsls,
    cgetsls_work_size,
    Complex<f32>,
    'C',
    true,
    cgeqr,
    cgemqr,
    cgelq,
    cgemlq
);
getsls_wrapper!(
    /// Complex Double Precision implementation of getsls
    zgetsls,
    zgetsls_work_size,
    Complex<f64>,
    'Z',
    true,
    zgeqr,
    zgemqr,
    zgelq,
    zgemlq
);

/// Optimal and minimal workspace sizes (`LWORK = -1` / `-2`):
/// `(tsize + lwork)` for each, as `work(1)` would report them.
fn wsizes<T: Scalar + Number>(k: &Kernels<T>, m: i32, n: i32, nrhs: i32) -> (i32, i32, Sizes) {
    let (s, apply) = if m >= n {
        let s = qr_sizes(k.prec, m, n);
        let a = 1.max(nrhs * s.nb);
        (s, a)
    } else {
        let s = lq_sizes(k.prec, m, n);
        let a = 1.max(nrhs * s.mb);
        (s, a)
    };
    let lwo = s.lwo.max(apply);
    let lwm = s.lwm.max(apply);
    (s.tszo + lwo, s.tszm + lwm, s)
}

fn getsls<T>(
    complex: bool,
    k: &Kernels<T>,
    trans: Trans,
    m: i32,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    b: &mut FortranArray<T>,
    ldb: i32,
    work: &mut FortranArray<T>,
) -> Result<i32>
where
    T: Jsv + Scalar + Number,
    T::Real: Ops,
{
    let lwork = work.get_data().len() as i32;
    let ht = if complex {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let tran = trans == ht;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if trans != Trans::NoTranspose && !tran {
        return bad(1, "TRANS must be N or T (C for complex)");
    } else if m < 0 {
        return bad(2, "M must be non-negative");
    } else if n < 0 {
        return bad(3, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(4, "NRHS must be non-negative");
    } else if lda < 1.max(m) {
        return bad(6, "LDA must be at least max(1, M)");
    } else if ldb < 1.max(m).max(n) {
        return bad(8, "LDB must be at least max(1, M, N)");
    }
    let empty = m.min(n).min(nrhs) == 0;
    let (wsizeo, wsizem, s) = if empty {
        (
            1,
            1,
            Sizes {
                tszo: 0,
                lwo: 0,
                tszm: 0,
                lwm: 0,
                mb: 0,
                nb: 0,
            },
        )
    } else {
        wsizes(k, m, n, nrhs)
    };
    let r = |v: i32| T::from_real(<T::Real as num_core::NumCast>::from(v).unwrap());
    if lwork < wsizem {
        return bad(10, "WORK is too short");
    }
    work.get_data_mut()[0] = r(wsizeo);
    let apply = if m >= n {
        1.max(nrhs * s.nb)
    } else {
        1.max(nrhs * s.mb)
    };
    let (lw1, lw2) = if lwork < wsizeo {
        (s.tszm, s.lwm.max(apply))
    } else {
        (s.tszo, s.lwo.max(apply))
    };
    let tzero = T::zero();
    let (mu, nu, rh, ld, ldbu) = (
        m as usize,
        n as usize,
        nrhs as usize,
        lda as usize,
        ldb as usize,
    );
    if empty {
        laset('A', mu.max(nu), rh, tzero, tzero, b.get_data_mut(), 0, ldbu);
        return Ok(0);
    }
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let smlnum = <T::Real as Ops>::safe_min() / (<T::Real as Ops>::eps() * (one + one));
    let bignum = one / smlnum;
    let anrm = lange_max(mu, nu, a.get_data(), ld);
    let mut iascl = 0;
    if anrm > zero && anrm < smlnum {
        T::lascl_general(anrm, smlnum, m, n, a.get_data_mut(), lda)?;
        iascl = 1;
    } else if anrm > bignum {
        T::lascl_general(anrm, bignum, m, n, a.get_data_mut(), lda)?;
        iascl = 2;
    } else if anrm == zero {
        laset('A', mu.max(nu), rh, tzero, tzero, b.get_data_mut(), 0, ldbu);
        work.get_data_mut()[0] = r(s.tszo + s.lwo.max(apply));
        return Ok(0);
    }
    let brow = if tran { nu } else { mu };
    let bnrm = lange_max(brow, rh, b.get_data(), ldbu);
    let mut ibscl = 0;
    if bnrm > zero && bnrm < smlnum {
        T::lascl_general(bnrm, smlnum, brow as i32, nrhs, b.get_data_mut(), ldb)?;
        ibscl = 1;
    } else if bnrm > bignum {
        T::lascl_general(bnrm, bignum, brow as i32, nrhs, b.get_data_mut(), ldb)?;
        ibscl = 2;
    }
    // WORK(1:LW2) is scratch, WORK(LW2+1:LW2+LW1) holds T
    let (l1, l2) = (lw1 as usize, lw2 as usize);
    let mut wk = FortranArray::new(&work.get_data()[..l2], &[l2]);
    let mut tk = FortranArray::new(&work.get_data()[l2..l2 + l1], &[l1]);
    let scllen;
    if m >= n {
        (k.geqr)(m, n, a, lda, &mut tk, &mut wk)?;
        if !tran {
            (k.gemqr)(Side::Left, ht, m, nrhs, n, a, lda, &tk, b, ldb, &mut wk)?;
            let info = trtrs_kernel(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                nu,
                rh,
                a.get_data(),
                ld,
                b.get_data_mut(),
                ldbu,
            );
            if info > 0 {
                return Ok(info);
            }
            scllen = nu;
        } else {
            let info = trtrs_kernel(
                Uplo::Upper,
                ht,
                Diag::NonUnit,
                nu,
                rh,
                a.get_data(),
                ld,
                b.get_data_mut(),
                ldbu,
            );
            if info > 0 {
                return Ok(info);
            }
            for j in 0..rh {
                for i in nu..mu {
                    b.get_data_mut()[i + j * ldbu] = tzero;
                }
            }
            (k.gemqr)(
                Side::Left,
                Trans::NoTranspose,
                m,
                nrhs,
                n,
                a,
                lda,
                &tk,
                b,
                ldb,
                &mut wk,
            )?;
            scllen = mu;
        }
    } else {
        (k.gelq)(m, n, a, lda, &mut tk, &mut wk)?;
        if !tran {
            let info = trtrs_kernel(
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                mu,
                rh,
                a.get_data(),
                ld,
                b.get_data_mut(),
                ldbu,
            );
            if info > 0 {
                return Ok(info);
            }
            for j in 0..rh {
                for i in mu..nu {
                    b.get_data_mut()[i + j * ldbu] = tzero;
                }
            }
            (k.gemlq)(Side::Left, ht, n, nrhs, m, a, lda, &tk, b, ldb, &mut wk)?;
            scllen = nu;
        } else {
            (k.gemlq)(
                Side::Left,
                Trans::NoTranspose,
                n,
                nrhs,
                m,
                a,
                lda,
                &tk,
                b,
                ldb,
                &mut wk,
            )?;
            let info = trtrs_kernel(
                Uplo::Lower,
                ht,
                Diag::NonUnit,
                mu,
                rh,
                a.get_data(),
                ld,
                b.get_data_mut(),
                ldbu,
            );
            if info > 0 {
                return Ok(info);
            }
            scllen = mu;
        }
    }
    let sl = scllen as i32;
    if iascl == ibscl && iascl != 0 {
        // both were scaled the same way: undo it in one step
        T::lascl_general(anrm, bnrm, sl, nrhs, b.get_data_mut(), ldb)?;
    } else {
        match iascl {
            1 => T::lascl_general(anrm, smlnum, sl, nrhs, b.get_data_mut(), ldb)?,
            2 => T::lascl_general(anrm, bignum, sl, nrhs, b.get_data_mut(), ldb)?,
            _ => {}
        }
        match ibscl {
            1 => T::lascl_general(smlnum, bnrm, sl, nrhs, b.get_data_mut(), ldb)?,
            2 => T::lascl_general(bignum, bnrm, sl, nrhs, b.get_data_mut(), ldb)?,
            _ => {}
        }
    }
    work.get_data_mut()[0] = r(s.tszo + s.lwo.max(apply));
    Ok(0)
}
