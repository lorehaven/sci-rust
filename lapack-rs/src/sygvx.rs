//! Generalized symmetric-definite eigenproblem, selected eigenvalues: `sygvx`, `hegvx`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Selected eigenvalues and optionally eigenvectors of `A·x = λ·B·x`,
//! `A·B·x = λ·x` or `B·A·x = λ·x` with `A` symmetric (Hermitian) and `B`
//! positive definite: Cholesky of `B`, reduction by `sygst`, then `syevx`
//! (`heevx`), and the back-transformation of the `m` eigenvectors.
//!
//! # Arguments
//! As in the reference. `work(1)` returns the optimal length;
//! `sygvx_work_size` gives it. The complex routines take a real `rwork`
//! of `7n` entries.
//!
//! # Errors
//! `itype` (1), `jobz` (2), `range` (3), `n` (5), `lda` (7), `ldb` (9), `vu`
//! (11), `il` (12), `iu` (13), `ldz` (18), `work` (20).
//!
//! # Returns
//! `Ok(0)`; `Ok(i)` with `0 < i <= n`: `syevx` failed to converge `i`
//! eigenvectors; `Ok(n + i)`: the leading minor of order `i` of `B` is not
//! positive definite.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    clippy::missing_panics_doc,
    clippy::manual_midpoint,
    clippy::option_as_ref_deref
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::trmm::trmm;
use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{blk, put_block};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, EigJob, EigRange, Side, Trans, Uplo};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::syevx::{cheevx, dsyevx, ssyevx, zheevx};
use crate::sygst::{chegst, dsygst, ssygst, zhegst};

type Fa<T> = FortranArray<T>;
type Potrf<T> = fn(Uplo, i32, &mut Fa<T>, i32) -> Result<i32>;
type Sygst<T> = fn(i32, Uplo, i32, &mut Fa<T>, i32, &Fa<T>, i32) -> Result<()>;
type Evx<T, R> = fn(
    EigJob,
    EigRange,
    Uplo,
    i32,
    &mut Fa<T>,
    i32,
    R,
    R,
    i32,
    i32,
    R,
    &mut i32,
    &mut Fa<R>,
    &mut Fa<T>,
    i32,
    &mut Fa<T>,
    Option<&mut Fa<R>>,
    &mut Fa<i32>,
    &mut Fa<i32>,
) -> Result<i32>;

fn lwkopt(uplo: Uplo, n: i32, complex: bool, name: &str) -> (i32, i32) {
    let nb = ilaenv(1, name, &uplo.to_char().to_string(), n, -1, -1, -1);
    if complex {
        (1.max(2 * n), 1.max((nb + 1) * n))
    } else {
        let lwkmin = 1.max(8 * n);
        (lwkmin, lwkmin.max((nb + 3) * n))
    }
}

macro_rules! sygvx_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $complex:expr, $nm:literal,
     $potrf:ident, $sygst:ident, $evx:expr, ($($rw:ident)?)) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32, jobz: EigJob, range: EigRange, uplo: Uplo, n: i32,
            a: &mut FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>, ldb: i32, vl: $r,
            vu: $r, il: i32, iu: i32, abstol: $r, m: &mut i32, w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>, ldz: i32, work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>,)? iwork: &mut FortranArray<i32>,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let rwork: Option<&mut FortranArray<$r>> = None $(.or(Some($rw)))?;
            sygvx::<$t, $r>(
                itype, jobz, range, uplo, n, a, lda, b, ldb, vl, vu, il, iu, abstol, m, w, z, ldz,
                work, rwork, iwork, ifail, $complex, $nm, $potrf, $sygst, $evx,
            )
        }

        /// The `work` length this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> i32 {
            lwkopt(uplo, n, $complex, $nm).1
        }
    };
}

sygvx_wrapper!(
    /// Real Single Precision implementation of `sygvx`
    ssygvx,
    ssygvx_work_size,
    f32,
    f32,
    false,
    "SSYTRD",
    spotrf,
    ssygst,
    |j, r, u, n, a, lda, vl, vu, il, iu, at, m, w, z, ldz, work, _rw, iw, ifail| {
        ssyevx(
            j, r, u, n, a, lda, vl, vu, il, iu, at, m, w, z, ldz, work, iw, ifail,
        )
    },
    ()
);
sygvx_wrapper!(
    /// Real Double Precision implementation of `sygvx`
    dsygvx,
    dsygvx_work_size,
    f64,
    f64,
    false,
    "DSYTRD",
    dpotrf,
    dsygst,
    |j, r, u, n, a, lda, vl, vu, il, iu, at, m, w, z, ldz, work, _rw, iw, ifail| {
        dsyevx(
            j, r, u, n, a, lda, vl, vu, il, iu, at, m, w, z, ldz, work, iw, ifail,
        )
    },
    ()
);
sygvx_wrapper!(
    /// Complex Single Precision implementation of `hegvx`
    chegvx,
    chegvx_work_size,
    Complex<f32>,
    f32,
    true,
    "CHETRD",
    cpotrf,
    chegst,
    |j, r, u, n, a, lda, vl, vu, il, iu, at, m, w, z, ldz, work, rw, iw, ifail| {
        cheevx(
            j,
            r,
            u,
            n,
            a,
            lda,
            vl,
            vu,
            il,
            iu,
            at,
            m,
            w,
            z,
            ldz,
            work,
            rw.expect("rwork"),
            iw,
            ifail,
        )
    },
    (rwork)
);
sygvx_wrapper!(
    /// Complex Double Precision implementation of `hegvx`
    zhegvx,
    zhegvx_work_size,
    Complex<f64>,
    f64,
    true,
    "ZHETRD",
    zpotrf,
    zhegst,
    |j, r, u, n, a, lda, vl, vu, il, iu, at, m, w, z, ldz, work, rw, iw, ifail| {
        zheevx(
            j,
            r,
            u,
            n,
            a,
            lda,
            vl,
            vu,
            il,
            iu,
            at,
            m,
            w,
            z,
            ldz,
            work,
            rw.expect("rwork"),
            iw,
            ifail,
        )
    },
    (rwork)
);

fn sygvx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    itype: i32,
    jobz: EigJob,
    range: EigRange,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    b: &mut Fa<T>,
    ldb: i32,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    abstol: R,
    m: &mut i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    work: &mut Fa<T>,
    rwork: Option<&mut Fa<R>>,
    iwork: &mut Fa<i32>,
    ifail: &mut Fa<i32>,
    complex: bool,
    name: &str,
    potrf: Potrf<T>,
    sygst: Sygst<T>,
    evx: Evx<T, R>,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    let upper = uplo == Uplo::Upper;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    if !(1..=3).contains(&itype) {
        return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, N)",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDB must be at least max(1, N)",
        ));
    }
    if valeig {
        if n > 0 && vu <= vl {
            return Err(LapackError::invalid_argument(11, "VU must exceed VL"));
        }
    } else if indeig {
        if il < 1 || il > 1.max(n) {
            return Err(LapackError::invalid_argument(
                12,
                "IL must be in 1..=max(1, N)",
            ));
        }
        if iu < n.min(il) || iu > n {
            return Err(LapackError::invalid_argument(
                13,
                "IU must be in min(N, IL)..=N",
            ));
        }
    }
    if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(18, "LDZ is too small"));
    }
    let (lwkmin, lwkopt) = lwkopt(uplo, n, complex, name);
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = T::from_real(as_r(lwkopt));
    if (work.get_data().len() as i32) < lwkmin {
        return Err(LapackError::invalid_argument(20, "WORK is too short"));
    }
    *m = 0;
    if n == 0 {
        return Ok(0);
    }
    let info = potrf(uplo, n, b, ldb)?;
    if info != 0 {
        return Ok(n + info);
    }
    sygst(itype, uplo, n, a, lda, b, ldb)?;
    let info = evx(
        jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, work, rwork, iwork,
        ifail,
    )?;
    if wantz {
        if info > 0 {
            *m = info - 1;
        }
        let (one, ldzu, ldbu, nu, mu) = (
            T::one(),
            ldz as usize,
            ldb as usize,
            n as usize,
            *m as usize,
        );
        let (bm, ldbm) = blk(b.get_data(), 0, ldbu, nu, nu);
        let (mut zm, ldzm) = blk(z.get_data(), 0, ldzu, nu, mu);
        if itype == 1 || itype == 2 {
            let trans = if upper {
                Trans::NoTranspose
            } else {
                Trans::ConjugateTranspose
            };
            trsm(
                Side::Left,
                uplo,
                trans,
                Diag::NonUnit,
                n,
                *m,
                one,
                &bm,
                ldbm,
                &mut zm,
                ldzm,
            )?;
        } else {
            let trans = if upper {
                Trans::ConjugateTranspose
            } else {
                Trans::NoTranspose
            };
            trmm(
                Side::Left,
                uplo,
                trans,
                Diag::NonUnit,
                n,
                *m,
                one,
                &bm,
                ldbm,
                &mut zm,
                ldzm,
            )?;
        }
        put_block(z.get_data_mut(), 0, ldzu, nu, mu, &zm);
    }
    work.get_data_mut()[0] = T::from_real(as_r(lwkopt));
    Ok(info)
}
