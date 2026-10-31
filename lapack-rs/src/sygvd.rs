//! Generalized symmetric-definite eigenproblem, divide and conquer: `sygvd`, `hegvd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Eigenvalues and optionally eigenvectors of `A·x = λ·B·x`,
//! `A·B·x = λ·x` or `B·A·x = λ·x` with `A` symmetric (Hermitian) and `B`
//! positive definite: Cholesky of `B`, reduction by `sygst`, then `syevd`
//! (`heevd`), and the back-transformation of the eigenvectors.
//!
//! # Arguments
//! - `itype`, `jobz`, `uplo`, `n`, `a`, `lda`, `b`, `ldb`, `w`: As in the
//!   reference.
//! - `work`, `rwork` (complex), `iwork`: The workspaces; `work(1)`,
//!   `rwork(1)` and `iwork(1)` return the optimal lengths and
//!   `sygvd_work_size` the minimum.
//!
//! # Errors
//! `itype` (1), `jobz` (2), `n` (4), `lda` (6), `ldb` (8), `work` (11),
//! `iwork` (13) real; complex `work` (11), `rwork` (13), `iwork` (15).
//!
//! # Returns
//! `Ok(0)`; `Ok(i)` with `0 < i <= n`: `syevd` did not converge; `Ok(n + i)`:
//! the leading minor of order `i` of `B` is not positive definite.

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
use crate::options::{Diag, EigJob, Side, Trans, Uplo};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::syevd::{cheevd, dsyevd, ssyevd, zheevd};
use crate::sygst::{chegst, dsygst, ssygst, zhegst};

type Fa<T> = FortranArray<T>;
type Potrf<T> = fn(Uplo, i32, &mut Fa<T>, i32) -> Result<i32>;
type Sygst<T> = fn(i32, Uplo, i32, &mut Fa<T>, i32, &Fa<T>, i32) -> Result<()>;
type Evd<T, R> = fn(
    EigJob,
    Uplo,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<R>,
    &mut Fa<T>,
    Option<&mut Fa<R>>,
    &mut Fa<i32>,
) -> Result<i32>;

/// `(lwmin, lrwmin, liwmin)`.
fn sizes(jobz: EigJob, n: i32, complex: bool) -> (i32, i32, i32) {
    let wantz = jobz == EigJob::Vectors;
    if n <= 1 {
        return (1, 1, 1);
    }
    if complex {
        if wantz {
            (2 * n + n * n, 1 + 5 * n + 2 * n * n, 3 + 5 * n)
        } else {
            (n + 1, n, 1)
        }
    } else if wantz {
        (1 + 6 * n + 2 * n * n, 0, 3 + 5 * n)
    } else {
        (2 * n + 1, 0, 1)
    }
}

macro_rules! sygvd_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $complex:expr, $potrf:ident,
     $sygst:ident, $evd:expr, ($($rw:ident)?)) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32, jobz: EigJob, uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, w: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>, $($rw: &mut FortranArray<$r>,)?
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let rwork: Option<&mut FortranArray<$r>> = None $(.or(Some($rw)))?;
            sygvd::<$t, $r>(itype, jobz, uplo, n, a, lda, b, ldb, w, work, rwork, iwork, $complex, $potrf, $sygst, $evd)
        }

        /// `(lwork, lrwork, liwork)`: the minimum workspace lengths (`lrwork` is
        /// zero for the real routines).
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32, i32) {
            sizes(jobz, n, $complex)
        }
    };
}

sygvd_wrapper!(
    /// Real Single Precision implementation of `sygvd`
    ssygvd,
    ssygvd_work_size,
    f32,
    f32,
    false,
    spotrf,
    ssygst,
    |j, u, n, a, lda, w, work, _rw, iw| ssyevd(j, u, n, a, lda, w, work, iw),
    ()
);
sygvd_wrapper!(
    /// Real Double Precision implementation of `sygvd`
    dsygvd,
    dsygvd_work_size,
    f64,
    f64,
    false,
    dpotrf,
    dsygst,
    |j, u, n, a, lda, w, work, _rw, iw| dsyevd(j, u, n, a, lda, w, work, iw),
    ()
);
sygvd_wrapper!(
    /// Complex Single Precision implementation of `hegvd`
    chegvd,
    chegvd_work_size,
    Complex<f32>,
    f32,
    true,
    cpotrf,
    chegst,
    |j, u, n, a, lda, w, work, rw, iw| cheevd(j, u, n, a, lda, w, work, rw.expect("rwork"), iw),
    (rwork)
);
sygvd_wrapper!(
    /// Complex Double Precision implementation of `hegvd`
    zhegvd,
    zhegvd_work_size,
    Complex<f64>,
    f64,
    true,
    zpotrf,
    zhegst,
    |j, u, n, a, lda, w, work, rw, iw| zheevd(j, u, n, a, lda, w, work, rw.expect("rwork"), iw),
    (rwork)
);

fn sygvd<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    itype: i32,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    b: &mut Fa<T>,
    ldb: i32,
    w: &mut Fa<R>,
    work: &mut Fa<T>,
    mut rwork: Option<&mut Fa<R>>,
    iwork: &mut Fa<i32>,
    complex: bool,
    potrf: Potrf<T>,
    sygst: Sygst<T>,
    evd: Evd<T, R>,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    let upper = uplo == Uplo::Upper;
    let (lwmin, lrwmin, liwmin) = sizes(jobz, n, complex);
    if !(1..=3).contains(&itype) {
        return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, N)",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDB must be at least max(1, N)",
        ));
    }
    let as_r = |x: i32| R::from(x).expect("fits");
    let (mut lopt, mut lropt, mut liopt) = (lwmin, lrwmin, liwmin);
    work.get_data_mut()[0] = T::from_real(as_r(lopt));
    if complex {
        rwork.as_mut().expect("rwork").get_data_mut()[0] = as_r(lropt);
    }
    iwork.get_data_mut()[0] = liopt;
    let lwork = work.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(11, "WORK is too short"));
    }
    if complex {
        if (rwork.as_ref().expect("rwork").get_data().len() as i32) < lrwmin {
            return Err(LapackError::invalid_argument(13, "RWORK is too short"));
        } else if liwork < liwmin {
            return Err(LapackError::invalid_argument(15, "IWORK is too short"));
        }
    } else if liwork < liwmin {
        return Err(LapackError::invalid_argument(13, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    let info = potrf(uplo, n, b, ldb)?;
    if info != 0 {
        return Ok(n + info);
    }
    sygst(itype, uplo, n, a, lda, b, ldb)?;
    let info = evd(
        jobz,
        uplo,
        n,
        a,
        lda,
        w,
        work,
        rwork.as_mut().map(|r| &mut **r),
        iwork,
    )?;
    lopt = lopt.max(work.get_data()[0].real_part().to_i32().unwrap_or(0));
    if complex {
        lropt = lropt.max(
            rwork.as_ref().expect("rwork").get_data()[0]
                .to_i32()
                .unwrap_or(0),
        );
    }
    liopt = liopt.max(iwork.get_data()[0]);
    if wantz && info == 0 {
        let (one, ld, ldbu, nu) = (T::one(), lda as usize, ldb as usize, n as usize);
        let (bm, ldbm) = blk(b.get_data(), 0, ldbu, nu, nu);
        let (mut am, ldam) = blk(a.get_data(), 0, ld, nu, nu);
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
                n,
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
                n,
                one,
                &bm,
                ldbm,
                &mut am,
                ldam,
            )?;
        }
        put_block(a.get_data_mut(), 0, ld, nu, nu, &am);
    }
    work.get_data_mut()[0] = T::from_real(as_r(lopt));
    if complex {
        rwork.as_mut().expect("rwork").get_data_mut()[0] = as_r(lropt);
    }
    iwork.get_data_mut()[0] = liopt;
    Ok(info)
}
