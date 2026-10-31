//! Computes all eigenvalues and, optionally, eigenvectors of a generalized
//! symmetric-definite (Hermitian-definite) eigenproblem.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sygv` computes all the eigenvalues, and optionally the eigenvectors, of
//! `A*x = λ*B*x` (`itype = 1`), `A*B*x = λ*x` (`itype = 2`) or
//! `B*A*x = λ*x` (`itype = 3`), where `A` is symmetric (Hermitian) and `B` is
//! symmetric (Hermitian) positive definite. `B` is factored with
//! [`crate::potrf`], the problem is reduced with [`crate::sygst`], solved
//! with [`crate::syev`], and the eigenvectors are back-transformed.
//!
//! The real forms are `ssygv`/`dsygv`; the complex ones `chegv`/`zhegv`
//! (which take an extra real workspace `rwork`).
//!
//! # Arguments
//! - `itype`: The problem type, 1, 2 or 3.
//! - `jobz`: [`EigJob::NoVectors`] or [`EigJob::Vectors`].
//! - `uplo`: Whether the upper or lower triangles of `A` and `B` are stored.
//! - `n`: The order of `A` and `B`.
//! - `a`, `lda`: `[in,out]` the matrix; on exit, with `Vectors`, the
//!   eigenvectors normalized so that `Zᴴ*B*Z = I` (`itype` 1, 2) or
//!   `Zᴴ*inv(B)*Z = I` (`itype` 3).
//! - `b`, `ldb`: `[in,out]` the matrix `B`; on exit the triangular Cholesky
//!   factor.
//! - `w`: The eigenvalues in ascending order (out).
//! - `work`: Workspace; its length is the reference's `LWORK`, at least
//!   `max(1, 3n-1)` (real) or `max(1, 2n-1)` (complex); the `*_work_size`
//!   functions give the optimum. `work(1)` holds the optimal length on exit.
//! - `rwork` (complex only): real workspace, dimension `max(1, 3n-2)`.
//!
//! # Errors
//! Validates `itype` (1), `jobz` (2), `n` (4), `lda` (6), `ldb` (8) and the
//! length of `work` (10).
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `0 < i <= n`: the eigenvalue algorithm
//! failed to converge. `Ok(n + i)`: the leading minor of order `i` of `B` is
//! not positive definite.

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

use crate::blas::trmm::trmm;
use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{blk, put_block};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, EigJob, Side, Trans, Uplo};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::syev::{cheev, dsyev, ssyev, zheev};
use crate::sygst::{chegst, dsygst, ssygst, zhegst};

type Potrf<T> = fn(Uplo, i32, &mut FortranArray<T>, i32) -> Result<i32>;
type Sygst<T> = fn(i32, Uplo, i32, &mut FortranArray<T>, i32, &FortranArray<T>, i32) -> Result<()>;

struct Kit<T: Number, R: Number> {
    complex: bool,
    trdname: &'static str,
    potrf: Potrf<T>,
    sygst: Sygst<T>,
    syev: fn(
        EigJob,
        Uplo,
        i32,
        &mut FortranArray<T>,
        i32,
        &mut FortranArray<R>,
        &mut FortranArray<T>,
        Option<&mut FortranArray<R>>,
    ) -> Result<i32>,
}

macro_rules! sygv_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $complex:expr, $nm:literal,
     $potrf:ident, $sygst:ident, $syev:expr, ($($rw:ident)?)) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32,
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &mut FortranArray<$t>,
            ldb: i32,
            w: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>)?
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                complex: $complex,
                trdname: $nm,
                potrf: $potrf,
                sygst: $sygst,
                syev: $syev,
            };
            let rwork: Option<&mut FortranArray<$r>> = None $(.or(Some($rw)))?;
            sygv(itype, jobz, uplo, n, a, lda, b, ldb, w, work, rwork, &kit)
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> i32 {
            sygv_work_size(uplo, n, $complex, $nm)
        }
    };
}

sygv_wrapper!(
    /// Real Single Precision implementation of sygv
    ssygv,
    ssygv_work_size,
    f32,
    f32,
    false,
    "SSYTRD",
    spotrf,
    ssygst,
    |j, u, n, a, lda, w, work, _rw| ssyev(j, u, n, a, lda, w, work),
    ()
);
sygv_wrapper!(
    /// Real Double Precision implementation of sygv
    dsygv,
    dsygv_work_size,
    f64,
    f64,
    false,
    "DSYTRD",
    dpotrf,
    dsygst,
    |j, u, n, a, lda, w, work, _rw| dsyev(j, u, n, a, lda, w, work),
    ()
);
sygv_wrapper!(
    /// Complex Single Precision implementation of hegv
    chegv,
    chegv_work_size,
    num_core::complex::Complex<f32>,
    f32,
    true,
    "CHETRD",
    cpotrf,
    chegst,
    |j, u, n, a, lda, w, work, rw| cheev(j, u, n, a, lda, w, work, rw.expect("rwork")),
    (rwork)
);
sygv_wrapper!(
    /// Complex Double Precision implementation of hegv
    zhegv,
    zhegv_work_size,
    num_core::complex::Complex<f64>,
    f64,
    true,
    "ZHETRD",
    zpotrf,
    zhegst,
    |j, u, n, a, lda, w, work, rw| zheev(j, u, n, a, lda, w, work, rw.expect("rwork")),
    (rwork)
);

fn sygv_work_size(uplo: Uplo, n: i32, complex: bool, trdname: &str) -> i32 {
    let nb = ilaenv(1, trdname, &uplo.to_char().to_string(), n, -1, -1, -1);
    if complex {
        1.max((nb + 1) * n)
    } else {
        (1.max(3 * n - 1)).max((nb + 2) * n)
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn sygv<T, R>(
    itype: i32,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    b: &mut FortranArray<T>,
    ldb: i32,
    w: &mut FortranArray<R>,
    work: &mut FortranArray<T>,
    rwork: Option<&mut FortranArray<R>>,
    kit: &Kit<T, R>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let wantz = jobz == EigJob::Vectors;
    let upper = uplo == Uplo::Upper;
    let lwork = i32::try_from(work.get_data().len()).unwrap_or(i32::MAX);
    if !(1..=3).contains(&itype) {
        return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDB must be at least max(1, N)",
        ));
    }
    let lwkmin = if kit.complex {
        1.max(2 * n - 1)
    } else {
        1.max(3 * n - 1)
    };
    let lwkopt = sygv_work_size(uplo, n, kit.complex, kit.trdname);
    work.get_data_mut()[0] = T::from_real(R::from(f64::from(lwkopt)).expect("fits"));
    if lwork < lwkmin {
        return Err(LapackError::invalid_argument(
            10,
            "WORK is too small for this problem",
        ));
    }
    if n == 0 {
        return Ok(0);
    }

    let info = (kit.potrf)(uplo, n, b, ldb)?;
    if info != 0 {
        return Ok(n + info);
    }
    (kit.sygst)(itype, uplo, n, a, lda, b, ldb)?;
    let info = (kit.syev)(jobz, uplo, n, a, lda, w, work, rwork)?;

    if wantz {
        let neig = if info > 0 { info - 1 } else { n };
        let (one, ld, ldbu) = (T::one(), lda as usize, ldb as usize);
        let nu = n as usize;
        let (bm, ldbm) = blk(b.get_data(), 0, ldbu, nu, nu);
        let (mut am, ldam) = blk(a.get_data(), 0, ld, nu, neig as usize);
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
                neig,
                one,
                &bm,
                ldbm,
                &mut am,
                ldam,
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
                neig,
                one,
                &bm,
                ldbm,
                &mut am,
                ldam,
            )?;
        }
        put_block(a.get_data_mut(), 0, ld, nu, neig as usize, &am);
    }
    work.get_data_mut()[0] = T::from_real(R::from(f64::from(lwkopt)).expect("fits"));
    Ok(info)
}
