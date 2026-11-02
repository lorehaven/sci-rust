//! Computes all eigenvalues and, optionally, eigenvectors of a real
//! symmetric (complex Hermitian) matrix using the divide and conquer
//! algorithm.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `syevd` computes all eigenvalues and, optionally, eigenvectors of a real
//! symmetric matrix `A`. The matrix is reduced to tridiagonal form
//! ([`crate::sytrd`]); the eigenvalues alone are found with
//! [`crate::sterf`], and the eigenvectors with [`crate::stedc`]
//! (divide and conquer) followed by [`crate::ormtr`]. The complex
//! counterpart `heevd` does the same for a Hermitian matrix. Compared with
//! [`crate::syev`] it needs more workspace but is much faster for large
//! matrices with eigenvectors.
//!
//! The real forms are `ssyevd`/`dsyevd`; the complex ones `cheevd`/`zheevd`
//! (which take an extra real workspace `rwork`).
//!
//! # Arguments
//! - `jobz`: [`EigJob::NoVectors`] or [`EigJob::Vectors`].
//! - `uplo`: Which triangle of `A` is stored.
//! - `n`, `a`, `lda`: The matrix; on exit, with `Vectors`, the orthonormal
//!   eigenvectors (otherwise destroyed).
//! - `w`: `[out]` the eigenvalues in ascending order.
//! - `work`: Workspace; its length is the reference's `LWORK`.
//!   `*_work_size` gives the optimal and minimal lengths.
//! - `rwork` (complex): real workspace (`LRWORK`).
//! - `iwork`: integer workspace (`LIWORK`).
//!
//! # Errors
//! Validates `n` (3), `lda` (5) and the lengths of `work` (7), and `iwork`
//! (8; for complex `rwork` is 8 and `iwork` 9).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0` and `jobz = NoVectors`: `i`
//! off-diagonal elements did not converge to zero; with `Vectors`: the
//! algorithm failed on the submatrix in rows and columns `i/(n+1)` through
//! `mod(i, n+1)`.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhe::{clanhe, zlanhe};
use crate::lansy::{dlansy, slansy};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{Compz, EigJob, MatrixType, Norm, Side, Trans, Uplo};
use crate::ormtr::{cunmtr, dormtr, sormtr, zunmtr};
use crate::stedc::{cstedc, dstedc, sstedc, zstedc};
use crate::sterf::{dsterf, ssterf};
use crate::sytrd::{chetrd, dsytrd, ssytrd, zhetrd};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: RealScalar> {
    trd_name: &'static str,
    safmin: R,
    eps: R,
    sytrd: fn(
        Uplo,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        &mut Fa<T>,
    ) -> Result<()>,
    ormtr: fn(
        Side,
        Uplo,
        Trans,
        i32,
        i32,
        &Fa<T>,
        i32,
        &Fa<T>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    lan: fn(Norm, Uplo, i32, &Fa<T>, i32, &mut Fa<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
}

fn scale_kind(uplo: Uplo) -> MatrixType {
    if uplo == Uplo::Lower {
        MatrixType::LowerTriangular
    } else {
        MatrixType::UpperTriangular
    }
}

// ------------------------------------------------------------------ real ---

macro_rules! syevd_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $nm:literal, $sytrd:ident,
     $ormtr:ident, $sterf:ident, $stedc:ident, $lan:ident, $lascl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            w: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $t> {
                trd_name: $nm,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sytrd: $sytrd,
                ormtr: $ormtr,
                sterf: $sterf,
                lan: $lan,
                lascl: $lascl,
            };
            syevd_r(jobz, uplo, n, a, lda, w, work, iwork, &kit, $stedc)
        }

        /// `(lwork, liwork)`: the optimal workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, uplo: Uplo, n: i32) -> (i32, i32) {
            let (_, _, lopt, liopt) = real_sizes(jobz, uplo, n, $nm);
            (lopt, liopt)
        }
    };
}

syevd_real!(
    /// Real Single Precision implementation of `syevd`
    ssyevd,
    ssyevd_work_size,
    f32,
    slamch,
    "SSYTRD",
    ssytrd,
    sormtr,
    ssterf,
    sstedc,
    slansy,
    slascl
);
syevd_real!(
    /// Real Double Precision implementation of `syevd`
    dsyevd,
    dsyevd_work_size,
    f64,
    dlamch,
    "DSYTRD",
    dsytrd,
    dormtr,
    dsterf,
    dstedc,
    dlansy,
    dlascl
);

/// `(lwmin, liwmin, lopt, liopt)`.
fn real_sizes(jobz: EigJob, uplo: Uplo, n: i32, trd: &str) -> (i32, i32, i32, i32) {
    if n <= 1 {
        return (1, 1, 1, 1);
    }
    let (liwmin, lwmin) = if jobz == EigJob::Vectors {
        (3 + 5 * n, 1 + 6 * n + 2 * n * n)
    } else {
        (1, 2 * n + 1)
    };
    let lopt = lwmin.max(2 * n + n * ilaenv(1, trd, &uplo.to_char().to_string(), n, -1, -1, -1));
    (lwmin, liwmin, lopt, liwmin)
}

fn syevd_r<R: RealScalar + Number>(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<R>,
    lda: i32,
    w: &mut Fa<R>,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<R, R>,
    stedc: fn(
        Compz,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let wantz = jobz == EigJob::Vectors;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let (lwmin, liwmin, lopt, liopt) = real_sizes(jobz, uplo, n, kit.trd_name);
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = as_r(lopt);
    iwork.get_data_mut()[0] = liopt;
    let lwork = work.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(7, "WORK is too short"));
    }
    if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(8, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        w.get_data_mut()[0] = a.get_data()[0];
        if wantz {
            a.get_data_mut()[0] = one;
        }
        return Ok(0);
    }
    // Get machine constants.
    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();
    // Scale matrix to allowable range, if necessary.
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, a, lda, &mut dum);
    let mut iscale = false;
    let mut sigma = one;
    if anrm > zero && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        iscale = true;
        sigma = rmax / anrm;
    }
    if iscale {
        (kit.lascl)(scale_kind(uplo), 0, 0, one, sigma, n, n, a, lda)?;
    }
    let nu = n as usize;
    let indwrk = 2 * nu;
    // a workspace longer than the optimal length changes nothing in the callees: they are not given it
    let wlen = lwork.min(lopt) as usize;
    let llwork = wlen.saturating_sub(indwrk).max(1);
    let indwk2 = indwrk + nu * nu;
    let llwrk2 = wlen.saturating_sub(indwk2).max(1);
    let mut e = vector(&vec![zero; nu]);
    let mut tau = vector(&vec![zero; nu]);
    let mut wrk = vector(&vec![zero; llwork]);
    (kit.sytrd)(uplo, n, a, lda, w, &mut e, &mut tau, &mut wrk)?;
    let info;
    if wantz {
        let mut z = FortranArray::new(&vec![zero; nu * nu], &[nu, nu]);
        let mut wk2 = vector(&vec![zero; llwrk2]);
        info = stedc(Compz::Identity, n, w, &mut e, &mut z, n, &mut wk2, iwork)?;
        let mut wo = vector(&vec![zero; llwrk2.max(nu)]);
        (kit.ormtr)(
            Side::Left,
            uplo,
            Trans::NoTranspose,
            n,
            n,
            a,
            lda,
            &tau,
            &mut z,
            n,
            &mut wo,
        )?;
        // DLACPY('A', N, N, WORK(INDWRK), N, A, LDA)
        let ldau = lda as usize;
        for j in 0..nu {
            a.get_data_mut()[j * ldau..j * ldau + nu]
                .copy_from_slice(&z.get_data()[j * nu..j * nu + nu]);
        }
    } else {
        info = (kit.sterf)(n, w, &mut e)?;
    }
    if iscale {
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..nu] {
            *v = alpha * *v;
        }
    }
    work.get_data_mut()[0] = as_r(lopt);
    iwork.get_data_mut()[0] = liopt;
    Ok(info)
}

// --------------------------------------------------------------- complex ---

macro_rules! syevd_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lamch:ident, $nm:literal, $sytrd:ident,
     $ormtr:ident, $sterf:ident, $stedc:ident, $lan:ident, $lascl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            w: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                trd_name: $nm,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sytrd: $sytrd,
                ormtr: $ormtr,
                sterf: $sterf,
                lan: $lan,
                lascl: $lascl,
            };
            heevd(jobz, uplo, n, a, lda, w, work, rwork, iwork, &kit, $stedc)
        }

        /// `(lwork, lrwork, liwork)`: the optimal workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, uplo: Uplo, n: i32) -> (i32, i32, i32) {
            let (_, _, _, lopt, lropt, liopt) = complex_sizes(jobz, uplo, n, $nm);
            (lopt, lropt, liopt)
        }
    };
}

syevd_complex!(
    /// Complex Single Precision implementation of `heevd`
    cheevd,
    cheevd_work_size,
    Complex<f32>,
    f32,
    slamch,
    "CHETRD",
    chetrd,
    cunmtr,
    ssterf,
    cstedc,
    clanhe,
    clascl
);
syevd_complex!(
    /// Complex Double Precision implementation of `heevd`
    zheevd,
    zheevd_work_size,
    Complex<f64>,
    f64,
    dlamch,
    "ZHETRD",
    zhetrd,
    zunmtr,
    dsterf,
    zstedc,
    zlanhe,
    zlascl
);

/// `(lwmin, lrwmin, liwmin, lopt, lropt, liopt)`.
fn complex_sizes(jobz: EigJob, uplo: Uplo, n: i32, trd: &str) -> (i32, i32, i32, i32, i32, i32) {
    if n <= 1 {
        return (1, 1, 1, 1, 1, 1);
    }
    let (lwmin, lrwmin, liwmin) = if jobz == EigJob::Vectors {
        (2 * n + n * n, 1 + 5 * n + 2 * n * n, 3 + 5 * n)
    } else {
        (n + 1, n, 1)
    };
    let lopt = lwmin.max(n + n * ilaenv(1, trd, &uplo.to_char().to_string(), n, -1, -1, -1));
    (lwmin, lrwmin, liwmin, lopt, lrwmin, liwmin)
}

fn heevd<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    w: &mut Fa<R>,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<T, R>,
    stedc: fn(
        Compz,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let wantz = jobz == EigJob::Vectors;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let (lwmin, lrwmin, liwmin, lopt, lropt, liopt) = complex_sizes(jobz, uplo, n, kit.trd_name);
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = T::from_real(as_r(lopt));
    rwork.get_data_mut()[0] = as_r(lropt);
    iwork.get_data_mut()[0] = liopt;
    let lwork = work.get_data().len() as i32;
    let lrwork = rwork.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(7, "WORK is too short"));
    }
    if lrwork < lrwmin {
        return Err(LapackError::invalid_argument(8, "RWORK is too short"));
    }
    if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(9, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        w.get_data_mut()[0] = a.get_data()[0].real_part();
        if wantz {
            a.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, a, lda, &mut dum);
    let mut iscale = false;
    let mut sigma = one;
    if anrm > zero && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        iscale = true;
        sigma = rmax / anrm;
    }
    if iscale {
        (kit.lascl)(scale_kind(uplo), 0, 0, one, sigma, n, n, a, lda)?;
    }
    let nu = n as usize;
    let indwrk = nu;
    // a workspace longer than the optimal length changes nothing in the callees: they are not given it
    let wlen = lwork.min(lopt) as usize;
    let llwork = wlen.saturating_sub(indwrk).max(1);
    let indwk2 = indwrk + nu * nu;
    let llwrk2 = wlen.saturating_sub(indwk2).max(1);
    let indrwk = nu;
    let llrwk = (lrwork as usize).saturating_sub(indrwk).max(1);
    let mut e = vector(&vec![zero; nu]);
    let mut tau = vector(&vec![T::zero(); nu]);
    let mut wrk = vector(&vec![T::zero(); llwork]);
    (kit.sytrd)(uplo, n, a, lda, w, &mut e, &mut tau, &mut wrk)?;
    let info;
    if wantz {
        let mut z = FortranArray::new(&vec![T::zero(); nu * nu], &[nu, nu]);
        let mut wk2 = vector(&vec![T::zero(); llwrk2]);
        let mut rk = vector(&vec![zero; llrwk]);
        info = stedc(
            Compz::Identity,
            n,
            w,
            &mut e,
            &mut z,
            n,
            &mut wk2,
            &mut rk,
            iwork,
        )?;
        let mut wo = vector(&vec![T::zero(); llwrk2.max(nu)]);
        (kit.ormtr)(
            Side::Left,
            uplo,
            Trans::NoTranspose,
            n,
            n,
            a,
            lda,
            &tau,
            &mut z,
            n,
            &mut wo,
        )?;
        let ldau = lda as usize;
        for j in 0..nu {
            a.get_data_mut()[j * ldau..j * ldau + nu]
                .copy_from_slice(&z.get_data()[j * nu..j * nu + nu]);
        }
    } else {
        info = (kit.sterf)(n, w, &mut e)?;
    }
    if iscale {
        let imax = if info == 0 { n } else { info - 1 };
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..imax.max(0) as usize] {
            *v = alpha * *v;
        }
    }
    work.get_data_mut()[0] = T::from_real(as_r(lopt));
    rwork.get_data_mut()[0] = as_r(lropt);
    iwork.get_data_mut()[0] = liopt;
    Ok(info)
}
