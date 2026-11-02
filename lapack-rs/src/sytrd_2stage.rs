//! Two-stage tridiagonalization: `sytrd_2stage`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces `A` to band form ([`crate::sytrd_sy2sb`]) and then to
//! tridiagonal form ([`crate::sytrd_sb2st`]). Only `vect = NoVectors` is
//! supported, as in the reference.
//!
//! # Arguments
//! See the reference documentation. `lhous2` and `lwork` are the lengths of
//! `hous2` and `work`; `*_work_size` gives the minimal `(lhous2, lwork)`.
//!
//! # Errors
//! Validates `vect` (1), `uplo`-independent `n` (3), `lda` (5), `lhous2` (10)
//! and `lwork` (12).

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::ilaenv2stage::ilaenv2stage;
use crate::options::{EigJob, Uplo};
use crate::roundup_lwork::sroundup_lwork;
use crate::sytrd_sb2st::{chetrd_hb2st, dsytrd_sb2st, ssytrd_sb2st, zhetrd_hb2st};
use crate::sytrd_sy2sb::{chetrd_he2hb, dsytrd_sy2sb, ssytrd_sy2sb, zhetrd_he2hb};

type Fa<T> = FortranArray<T>;

macro_rules! sytrd_2stage_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $sy2sb:ident, $sb2st:ident,
     $roundup:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            vect: EigJob,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            tau: &mut FortranArray<$t>,
            hous2: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let ru: fn(i32) -> $r = $roundup;
            let (lhmin, lwmin, kd) = sizes(vect, n, $nm);
            two_stage(
                vect, uplo, n, a, lda, d, e, tau, hous2, work, (lhmin, lwmin, kd),
                |x| <$t as Scalar>::from_real(ru(x)), $sy2sb, $sb2st,
            )
        }

        /// The minimal `(lhous2, lwork)`.
        #[must_use]
        pub fn $size(vect: EigJob, n: i32) -> (i32, i32) {
            let (h, w, _) = sizes(vect, n, $nm);
            (h, w)
        }
    };
}

sytrd_2stage_wrapper!(
    /// Real Single Precision implementation of `sytrd_2stage`
    ssytrd_2stage,
    ssytrd_2stage_work_size,
    f32,
    f32,
    "SSYTRD_2STAGE",
    ssytrd_sy2sb,
    ssytrd_sb2st,
    |x| x as f32
);
sytrd_2stage_wrapper!(
    /// Real Double Precision implementation of `sytrd_2stage`
    dsytrd_2stage,
    dsytrd_2stage_work_size,
    f64,
    f64,
    "DSYTRD_2STAGE",
    dsytrd_sy2sb,
    dsytrd_sb2st,
    f64::from
);
sytrd_2stage_wrapper!(
    /// Complex Single Precision implementation of `hetrd_2stage`
    chetrd_2stage,
    chetrd_2stage_work_size,
    Complex<f32>,
    f32,
    "CHETRD_2STAGE",
    chetrd_he2hb,
    chetrd_hb2st,
    sroundup_lwork
);
sytrd_2stage_wrapper!(
    /// Complex Double Precision implementation of `hetrd_2stage`
    zhetrd_2stage,
    zhetrd_2stage_work_size,
    Complex<f64>,
    f64,
    "ZHETRD_2STAGE",
    zhetrd_he2hb,
    zhetrd_hb2st,
    f64::from
);

/// `(lhmin, lwmin, kd)`.
fn sizes(vect: EigJob, n: i32, name: &str) -> (i32, i32, i32) {
    let v = if vect == EigJob::Vectors { "V" } else { "N" };
    let kd = ilaenv2stage(1, name, v, n, -1, -1, -1);
    let ib = ilaenv2stage(2, name, v, n, kd, -1, -1);
    if n == 0 {
        (1, 1, kd)
    } else {
        (
            ilaenv2stage(3, name, v, n, kd, ib, -1),
            ilaenv2stage(4, name, v, n, kd, ib, -1),
            kd,
        )
    }
}

type Sy2sb<T> =
    fn(Uplo, i32, i32, &mut Fa<T>, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>;
type Sb2st<T, R> = fn(
    bool,
    EigJob,
    Uplo,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<T>,
    &mut Fa<T>,
) -> Result<()>;

fn two_stage<T, R>(
    vect: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    tau: &mut Fa<T>,
    hous2: &mut Fa<T>,
    work: &mut Fa<T>,
    (lhmin, lwmin, kd): (i32, i32, i32),
    as_t: impl Fn(i32) -> T,
    sy2sb: Sy2sb<T>,
    sb2st: Sb2st<T, R>,
) -> Result<()>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let lhous2 = hous2.get_data().len() as i32;
    let lwork = work.get_data().len() as i32;
    if vect != EigJob::NoVectors {
        return Err(LapackError::invalid_argument(1, "VECT must be 'N'"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    } else if lhous2 < lhmin {
        return Err(LapackError::invalid_argument(10, "LHOUS2 is too small"));
    } else if lwork < lwmin {
        return Err(LapackError::invalid_argument(12, "LWORK is too small"));
    }
    hous2.get_data_mut()[0] = as_t(lhmin);
    work.get_data_mut()[0] = as_t(lwmin);
    if n == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(());
    }
    let ldab = kd + 1;
    let abn = (ldab * n) as usize;
    // the stages need what `lwmin` says; a longer caller workspace is not zero-filled and copied
    let lwrk = ((lwork - ldab * n) as usize).min((lwmin - ldab * n).max(1) as usize);
    let mut ab = FortranArray::new(&work.get_data()[..abn], &[ldab as usize, n as usize]);
    let mut wk = FortranArray::new(&vec![T::zero(); lwrk.max(1)], &[lwrk.max(1)]);
    sy2sb(uplo, n, kd, a, lda, &mut ab, ldab, tau, &mut wk)?;
    sb2st(true, vect, uplo, n, kd, &mut ab, ldab, d, e, hous2, &mut wk)?;
    work.get_data_mut()[..abn].copy_from_slice(ab.get_data());
    // Both stages leave their optimal workspace length in the first element
    // of the scratch part of `work`.
    if lwrk > 0 {
        work.get_data_mut()[abn] = wk.get_data()[0];
    }
    work.get_data_mut()[0] = as_t(lwmin);
    Ok(())
}
