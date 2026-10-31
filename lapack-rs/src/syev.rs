//! Computes all eigenvalues and, optionally, eigenvectors of a real
//! symmetric (complex Hermitian) matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `syev` computes all eigenvalues and, optionally, eigenvectors of a real
//! symmetric matrix `A`; the complex counterpart `heev` does the same for a
//! Hermitian matrix. The matrix is reduced to tridiagonal form
//! ([`crate::sytrd`]), after which the eigenvalues alone are found with
//! [`crate::sterf`], or the eigenvectors too with [`crate::orgtr`] and
//! [`crate::steqr`].
//!
//! The real forms are `ssyev`/`dsyev`; the complex ones `cheev`/`zheev`
//! (which take an extra real workspace `rwork`).
//!
//! # Arguments
//! - `jobz`: [`EigJob::NoVectors`] computes eigenvalues only;
//!   [`EigJob::Vectors`] also computes the eigenvectors.
//! - `uplo`: Whether the upper or lower triangle of `A` is stored.
//! - `n`: The order of `A`.
//! - `a`: `[in,out]` - on entry the matrix; on exit, with
//!   [`EigJob::Vectors`], the orthonormal eigenvectors (column `i` for
//!   eigenvalue `i`); otherwise the contents of the referenced triangle
//!   (including the diagonal) are destroyed.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `w`: The eigenvalues in ascending order, dimension `n` (out).
//! - `work`: Workspace; its length plays the reference's `LWORK`, at least
//!   `max(1, 3n-1)` (real) or `max(1, 2n-1)` (complex), and larger values
//!   select the blocked code paths ([`dsyev_work_size`] and friends give the
//!   optimum). `work(1)` holds the optimal length on exit.
//! - `rwork` (complex only): The reference's real workspace, dimension
//!   `max(1, 3n-2)`. It is accepted for signature compatibility; this
//!   implementation keeps the off-diagonal and QL/QR scratch in its own
//!   buffers, so its contents are neither read nor written.
//!
//! # Errors
//! Validates `n` (3), `lda` (5) and the length of `work` (7).
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `i > 0` means the QL/QR iteration did not
//! converge: `i` off-diagonal elements of an intermediate tridiagonal form
//! did not converge to zero.
//!
//! # Note
//! The matrix is scaled when its max-norm lies outside `[sqrt(smlnum),
//! sqrt(bignum)]`, and the eigenvalues are unscaled on the way out. Each
//! building block gets the same `lwork` the reference hands it
//! (`LWORK - INDWRK + 1`), since that steers its blocking. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhe::{clanhe, zlanhe};
use crate::lansy::{dlansy, slansy};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{Compz, EigJob, MatrixType, Norm, Uplo};
use crate::orgtr::{cungtr, dorgtr, sorgtr, zungtr};
use crate::steqr::{csteqr, dsteqr, ssteqr, zsteqr};
use crate::sterf::{dsterf, ssterf};
use crate::sytrd::{chetrd, dsytrd, ssytrd, zhetrd};

type Sytrd<T, R> = fn(
    Uplo,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;
type Orgtr<T> =
    fn(Uplo, i32, &mut FortranArray<T>, i32, &FortranArray<T>, &mut FortranArray<T>) -> Result<()>;
type Sterf<R> = fn(i32, &mut FortranArray<R>, &mut FortranArray<R>) -> Result<i32>;
type Steqr<T, R> = fn(
    Compz,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<R>,
) -> Result<i32>;
type Lan<T, R> = fn(Norm, Uplo, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R;
type Lascl<T, R> =
    fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<T>, i32) -> Result<()>;

/// Everything that differs between the four precisions.
struct Kit<T: Scalar<Real = R> + Number, R: RealScalar> {
    complex: bool,
    sytrd_name: &'static str,
    eps: R,
    safmin: R,
    sytrd: Sytrd<T, R>,
    orgtr: Orgtr<T>,
    sterf: Sterf<R>,
    steqr: Steqr<T, R>,
    lan: Lan<T, R>,
    lascl: Lascl<T, R>,
}

macro_rules! syev_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $complex:expr, $nm:literal, $lam:ident,
     $sytrd:ident, $orgtr:ident, $sterf:ident, $steqr:ident, $lan:ident, $lascl:ident) => {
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
        ) -> Result<i32> {
            let kit = Kit {
                complex: $complex,
                sytrd_name: $nm,
                eps: $lam(MachineParam::Precision),
                safmin: $lam(MachineParam::SafeMin),
                sytrd: $sytrd,
                orgtr: $orgtr,
                sterf: $sterf,
                steqr: $steqr,
                lan: $lan,
                lascl: $lascl,
            };
            syev(jobz, uplo, n, a, lda, w, work, rwork, &kit)
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> i32 {
            let nb = ilaenv(1, $nm, &uplo.to_char().to_string(), n, -1, -1, -1);
            1.max((nb + if $complex { 1 } else { 2 }) * n)
        }
    };
}

/// Real Single Precision implementation of `syev`. (`rwork` is unused for
/// real data and is therefore not a parameter.)
///
/// # Errors
///
/// See the module docs.
pub fn ssyev(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    w: &mut FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<i32> {
    let mut none = FortranArray::new(&[0.0_f32], &[1]);
    ssyev_impl(jobz, uplo, n, a, lda, w, work, &mut none)
}

/// Real Double Precision implementation of `syev`. (`rwork` is unused for
/// real data and is therefore not a parameter.)
///
/// # Errors
///
/// See the module docs.
pub fn dsyev(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    w: &mut FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<i32> {
    let mut none = FortranArray::new(&[0.0_f64], &[1]);
    dsyev_impl(jobz, uplo, n, a, lda, w, work, &mut none)
}

syev_wrapper!(
    /// Real Single Precision (private entry point)
    ssyev_impl,
    ssyev_work_size,
    f32,
    f32,
    false,
    "SSYTRD",
    slamch,
    ssytrd,
    sorgtr,
    ssterf,
    ssteqr,
    slansy,
    slascl
);
syev_wrapper!(
    /// Real Double Precision (private entry point)
    dsyev_impl,
    dsyev_work_size,
    f64,
    f64,
    false,
    "DSYTRD",
    dlamch,
    dsytrd,
    dorgtr,
    dsterf,
    dsteqr,
    dlansy,
    dlascl
);
syev_wrapper!(
    /// Complex Single Precision implementation of `heev`
    cheev,
    cheev_work_size,
    num_core::complex::Complex<f32>,
    f32,
    true,
    "CHETRD",
    slamch,
    chetrd,
    cungtr,
    ssterf,
    csteqr,
    clanhe,
    clascl
);
syev_wrapper!(
    /// Complex Double Precision implementation of `heev`
    zheev,
    zheev_work_size,
    num_core::complex::Complex<f64>,
    f64,
    true,
    "ZHETRD",
    dlamch,
    zhetrd,
    zungtr,
    dsterf,
    zsteqr,
    zlanhe,
    zlascl
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn syev<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    w: &mut FortranArray<R>,
    work: &mut FortranArray<T>,
    _rwork: &FortranArray<R>,
    kit: &Kit<T, R>,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let nb = ilaenv(
        1,
        kit.sytrd_name,
        &uplo.to_char().to_string(),
        n,
        -1,
        -1,
        -1,
    );
    let lwkopt = 1.max((nb + if kit.complex { 1 } else { 2 }) * n);
    let from_i32 = |x: i32| R::from(f64::from(x)).expect("an i32 fits every Float");
    work.get_data_mut()[0] = T::from_real(from_i32(lwkopt));
    let minwork = if kit.complex {
        1.max(2 * n - 1)
    } else {
        1.max(3 * n - 1)
    };
    if lwork < minwork {
        return Err(LapackError::invalid_argument(
            7,
            "WORK is shorter than the minimum workspace",
        ));
    }

    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        let a11: T = a[(1, 1)];
        w[1] = a11.real_part();
        work.get_data_mut()[0] = T::from_real(from_i32(if kit.complex { 1 } else { 2 }));
        if wantz {
            a[(1, 1)] = T::one();
        }
        return Ok(0);
    }

    // Get machine constants.
    let one = R::one();
    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();

    // Scale matrix to allowable range, if necessary.
    let mut dum = FortranArray::new(&[R::zero()], &[1]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, a, lda, &mut dum);
    let mut iscale = false;
    let mut sigma = one;
    if anrm > R::zero() && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        iscale = true;
        sigma = rmax / anrm;
    }
    if iscale {
        let kind = if uplo == Uplo::Lower {
            MatrixType::LowerTriangular
        } else {
            MatrixType::UpperTriangular
        };
        (kit.lascl)(kind, 0, 0, one, sigma, n, n, a, lda)?;
    }

    // Call SSYTRD to reduce symmetric matrix to tridiagonal form. The real
    // routine keeps E and TAU at the front of WORK; the complex one keeps E
    // in RWORK and TAU at the front of WORK.
    let indwrk = if kit.complex { n + 1 } else { 2 * n + 1 };
    let llwork = lwork - indwrk + 1;
    let nu = n as usize;
    let mut e = FortranArray::new(&vec![R::zero(); nu.max(2)], &[nu.max(2)]);
    let mut tau = FortranArray::new(&vec![T::zero(); nu.max(2)], &[nu.max(2)]);
    let ll = llwork.max(1) as usize;
    let mut scratch = FortranArray::new(&vec![T::zero(); ll], &[ll]);
    (kit.sytrd)(uplo, n, a, lda, w, &mut e, &mut tau, &mut scratch)?;

    // For eigenvalues only, call SSTERF. For eigenvectors, first call
    // SORGTR to generate the orthogonal matrix, then call SSTEQR.
    let info = if wantz {
        let mut scratch = FortranArray::new(&vec![T::zero(); ll], &[ll]);
        (kit.orgtr)(uplo, n, a, lda, &tau, &mut scratch)?;
        let wl = (2 * nu).saturating_sub(2).max(1);
        let mut ework = FortranArray::new(&vec![R::zero(); wl], &[wl]);
        (kit.steqr)(Compz::Update, n, w, &mut e, a, lda, &mut ework)?
    } else {
        (kit.sterf)(n, w, &mut e)?
    };

    // If matrix was scaled, then rescale eigenvalues appropriately.
    if iscale {
        let imax = if info == 0 { n } else { info - 1 };
        let alpha = one / sigma;
        for i in 1..=imax {
            let wi: R = w[i];
            w[i] = alpha * wi;
        }
    }

    // Set WORK(1) to optimal workspace size.
    work.get_data_mut()[0] = T::from_real(from_i32(lwkopt));
    Ok(info)
}
