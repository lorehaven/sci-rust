//! Generalized symmetric-definite band eigenproblem: `sbgv`, `sbgvd`, `sbgvx`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Eigenvalues and optionally eigenvectors of `A·x = λ·B·x` with `A`
//! symmetric (Hermitian, `hbgv*`) and `B` positive definite, both banded:
//! split Cholesky of `B` (`pbstf`), reduction to a standard banded problem
//! (`sbgst`), tridiagonalization (`sbtrd`), then QL/QR (`sbgv`), divide and
//! conquer (`sbgvd`) or bisection with inverse iteration (`sbgvx`).
//!
//! # Arguments
//! As in the reference. `bb` is overwritten by its split Cholesky factor and
//! `ab` is destroyed. `sbgvd` takes the usual workspaces (`work`, `rwork`
//! for the complex routine, `iwork`), and `*_work_size` gives the minima.
//!
//! # Errors
//! `sbgv`: `jobz` (1), `n` (3), `ka` (4), `kb` (5), `ldab` (7), `ldbb` (9),
//! `ldz` (12). `sbgvd` adds `work` (14), `iwork` (16) (complex `work` (14),
//! `rwork` (16), `iwork` (18)). `sbgvx`: `jobz` (1), `range` (2), `n` (4),
//! `ka` (5), `kb` (6), `ldab` (8), `ldbb` (10), `ldq` (12), `vu` (14), `il`
//! (15), `iu` (16), `ldz` (21).
//!
//! # Returns
//! `Ok(0)`; `Ok(i)`, `0 < i <= n`: convergence failures; `Ok(n + i)`: the
//! leading minor of order `i` of `B` is not positive definite.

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

use crate::blas::gemm::gemm;
use crate::blas::gemv::gemv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::options::{BandVect, Compz, EigJob, EigOrder, EigRange, Trans, Uplo};
use crate::pbstf::{cpbstf, dpbstf, spbstf, zpbstf};
use crate::sbgst::{chbgst, dsbgst, ssbgst, zhbgst};
use crate::sbtrd::{chbtrd, dsbtrd, ssbtrd, zhbtrd};
use crate::stebz::{dstebz, sstebz};
use crate::stedc::{cstedc, dstedc, sstedc, zstedc};
use crate::stein::{cstein, dstein, sstein, zstein};
use crate::steqr::{csteqr, dsteqr, ssteqr, zsteqr};
use crate::sterf::{dsterf, ssterf};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: Number> {
    pbstf: fn(Uplo, i32, i32, &mut Fa<T>, i32) -> Result<i32>,
    // (vect, uplo, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rwork)
    bgst: fn(
        BandVect,
        Uplo,
        i32,
        i32,
        i32,
        &mut Fa<T>,
        i32,
        &Fa<T>,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        &mut Fa<R>,
    ) -> Result<()>,
    sbtrd: fn(
        BandVect,
        Uplo,
        i32,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    steqr: fn(Compz, i32, &mut Fa<R>, &mut Fa<R>, &mut Fa<T>, i32, &mut Fa<R>) -> Result<i32>,
    stebz: fn(
        EigRange,
        EigOrder,
        i32,
        R,
        R,
        i32,
        i32,
        R,
        &Fa<R>,
        &Fa<R>,
        &mut i32,
        &mut i32,
        &mut Fa<R>,
        &mut Fa<i32>,
        &mut Fa<i32>,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
    stein: fn(
        i32,
        &Fa<R>,
        &Fa<R>,
        i32,
        &Fa<R>,
        &Fa<i32>,
        &Fa<i32>,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<i32>,
        &mut Fa<i32>,
    ) -> Result<i32>,
}

fn vect_of(jobz: EigJob) -> BandVect {
    if jobz == EigJob::Vectors {
        BandVect::Form
    } else {
        BandVect::NoQ
    }
}

fn update_of(jobz: EigJob) -> BandVect {
    if jobz == EigJob::Vectors {
        BandVect::Update
    } else {
        BandVect::NoQ
    }
}

fn checks(
    n: i32,
    ka: i32,
    kb: i32,
    ldab: i32,
    ldbb: i32,
    ldz: i32,
    wantz: bool,
    pos: [i32; 5],
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(
            pos[0],
            "N must be non-negative",
        ));
    } else if ka < 0 {
        return Err(LapackError::invalid_argument(
            pos[0] + 1,
            "KA must be non-negative",
        ));
    } else if kb < 0 || kb > ka {
        return Err(LapackError::invalid_argument(
            pos[0] + 2,
            "KB must be in 0..=KA",
        ));
    } else if ldab < ka + 1 {
        return Err(LapackError::invalid_argument(
            pos[1],
            "LDAB must be at least KA + 1",
        ));
    } else if ldbb < kb + 1 {
        return Err(LapackError::invalid_argument(
            pos[2],
            "LDBB must be at least KB + 1",
        ));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(pos[3], "LDZ is too small"));
    }
    let _ = pos[4];
    Ok(())
}

macro_rules! kit_of {
    ($t:ty, $r:ty, $pbstf:ident, $bgst:expr, $sbtrd:ident, $sterf:ident, $steqr:ident,
     $stebz:ident, $stein:ident) => {
        Kit::<$t, $r> {
            pbstf: $pbstf,
            bgst: $bgst,
            sbtrd: $sbtrd,
            sterf: $sterf,
            steqr: $steqr,
            stebz: $stebz,
            stein: $stein,
        }
    };
}

// ------------------------------------------------------------------ sbgv ---

macro_rules! sbgv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $pbstf:ident, $bgst:expr, $sbtrd:ident,
     $sterf:ident, $steqr:ident, $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, ka: i32, kb: i32, ab: &mut FortranArray<$t>, ldab: i32,
            bb: &mut FortranArray<$t>, ldbb: i32, w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>, ldz: i32,
        ) -> Result<i32> {
            let kit = kit_of!($t, $r, $pbstf, $bgst, $sbtrd, $sterf, $steqr, $stebz, $stein);
            sbgv(&kit, jobz, uplo, n, ka, kb, ab, ldab, bb, ldbb, w, z, ldz)
        }
    };
}

fn sbgv<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ka: i32,
    kb: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    bb: &mut Fa<T>,
    ldbb: i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    checks(n, ka, kb, ldab, ldbb, ldz, wantz, [3, 7, 9, 12, 0])?;
    if n == 0 {
        return Ok(0);
    }
    let info = (kit.pbstf)(uplo, n, kb, bb, ldbb)?;
    if info != 0 {
        return Ok(n + info);
    }
    let nu = n as usize;
    let mut e = vector(&vec![R::zero(); nu]);
    let mut wk = vector(&vec![T::zero(); 2 * nu]);
    let mut rwk = vector(&vec![R::zero(); 2 * nu]);
    (kit.bgst)(
        vect_of(jobz),
        uplo,
        n,
        ka,
        kb,
        ab,
        ldab,
        bb,
        ldbb,
        z,
        ldz,
        &mut wk,
        &mut rwk,
    )?;
    (kit.sbtrd)(
        update_of(jobz),
        uplo,
        n,
        ka,
        ab,
        ldab,
        w,
        &mut e,
        z,
        ldz,
        &mut wk,
    )?;
    if wantz {
        let mut ework = vector(&vec![R::zero(); (2 * nu).saturating_sub(2).max(1)]);
        (kit.steqr)(Compz::Update, n, w, &mut e, z, ldz, &mut ework)
    } else {
        (kit.sterf)(n, w, &mut e)
    }
}

sbgv_wrapper!(
    /// Real Single Precision implementation of `sbgv`
    ssbgv,
    f32,
    f32,
    spbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, _rw| ssbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work
    ),
    ssbtrd,
    ssterf,
    ssteqr,
    sstebz,
    sstein
);
sbgv_wrapper!(
    /// Real Double Precision implementation of `sbgv`
    dsbgv,
    f64,
    f64,
    dpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, _rw| dsbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work
    ),
    dsbtrd,
    dsterf,
    dsteqr,
    dstebz,
    dstein
);
sbgv_wrapper!(
    /// Complex Single Precision implementation of `hbgv`
    chbgv,
    Complex<f32>,
    f32,
    cpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw| chbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw
    ),
    chbtrd,
    ssterf,
    csteqr,
    sstebz,
    cstein
);
sbgv_wrapper!(
    /// Complex Double Precision implementation of `hbgv`
    zhbgv,
    Complex<f64>,
    f64,
    zpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw| zhbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw
    ),
    zhbtrd,
    dsterf,
    zsteqr,
    dstebz,
    zstein
);

// ----------------------------------------------------------------- sbgvd ---

fn sbgvd_sizes(jobz: EigJob, n: i32, complex: bool) -> (i32, i32, i32) {
    let wantz = jobz == EigJob::Vectors;
    if complex {
        if n <= 1 {
            (1 + n, 1 + n, 1)
        } else if wantz {
            (2 * n * n, 1 + 5 * n + 2 * n * n, 3 + 5 * n)
        } else {
            (n, n, 1)
        }
    } else if n <= 1 {
        (1, 0, 1)
    } else if wantz {
        (1 + 5 * n + 2 * n * n, 0, 3 + 5 * n)
    } else {
        (2 * n, 0, 1)
    }
}

macro_rules! sbgvd_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $pbstf:ident, $bgst:expr, $sbtrd:ident,
     $sterf:ident, $steqr:ident, $stebz:ident, $stein:ident, $stedc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, ka: i32, kb: i32, ab: &mut FortranArray<$t>, ldab: i32,
            bb: &mut FortranArray<$t>, ldbb: i32, w: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>, ldz: i32, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = kit_of!($t, $t, $pbstf, $bgst, $sbtrd, $sterf, $steqr, $stebz, $stein);
            sbgvd_real(&kit, jobz, uplo, n, ka, kb, ab, ldab, bb, ldbb, w, z, ldz, work, iwork, $stedc)
        }

        /// `(lwork, liwork)`: the minimum (and optimal) workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32) {
            let (lw, _, liw) = sbgvd_sizes(jobz, n, false);
            (lw, liw)
        }
    };
}

sbgvd_real!(
    /// Real Single Precision implementation of `sbgvd`
    ssbgvd,
    ssbgvd_work_size,
    f32,
    spbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, _rw| ssbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work
    ),
    ssbtrd,
    ssterf,
    ssteqr,
    sstebz,
    sstein,
    sstedc
);
sbgvd_real!(
    /// Real Double Precision implementation of `sbgvd`
    dsbgvd,
    dsbgvd_work_size,
    f64,
    dpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, _rw| dsbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work
    ),
    dsbtrd,
    dsterf,
    dsteqr,
    dstebz,
    dstein,
    dstedc
);

fn gemm_nn<T: Scalar + Number>(n: usize, z: &Fa<T>, ldz: usize, wmat: &[T]) -> Vec<T> {
    let a = {
        let mut v = Vec::with_capacity(n * n);
        for j in 0..n {
            v.extend_from_slice(&z.get_data()[j * ldz..j * ldz + n]);
        }
        FortranArray::new(&v, &[n, n])
    };
    let b = FortranArray::new(wmat, &[n, n]);
    let mut c = FortranArray::new(&vec![T::zero(); n * n], &[n, n]);
    let _ = gemm(
        Trans::NoTranspose,
        Trans::NoTranspose,
        n as i32,
        n as i32,
        n as i32,
        T::one(),
        &a,
        n as i32,
        &b,
        n as i32,
        T::zero(),
        &mut c,
        n as i32,
    );
    c.get_data().to_vec()
}

fn copy_to_z<T: Scalar + Number>(n: usize, src: &[T], z: &mut Fa<T>, ldz: usize) {
    for j in 0..n {
        z.get_data_mut()[j * ldz..j * ldz + n].copy_from_slice(&src[j * n..j * n + n]);
    }
}

fn sbgvd_real<R: RealScalar + Number>(
    kit: &Kit<R, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ka: i32,
    kb: i32,
    ab: &mut Fa<R>,
    ldab: i32,
    bb: &mut Fa<R>,
    ldbb: i32,
    w: &mut Fa<R>,
    z: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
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
    let wantz = jobz == EigJob::Vectors;
    let (lwmin, _, liwmin) = sbgvd_sizes(jobz, n, false);
    checks(n, ka, kb, ldab, ldbb, ldz, wantz, [3, 7, 9, 12, 0])?;
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = as_r(lwmin);
    iwork.get_data_mut()[0] = liwmin;
    let lwork = work.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(14, "WORK is too short"));
    } else if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(16, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    let info = (kit.pbstf)(uplo, n, kb, bb, ldbb)?;
    if info != 0 {
        return Ok(n + info);
    }
    let nu = n as usize;
    let mut e = vector(&vec![R::zero(); nu]);
    let mut wk = vector(&vec![R::zero(); 2 * nu]);
    let mut rwk = vector(&vec![R::zero(); 2 * nu]);
    (kit.bgst)(
        vect_of(jobz),
        uplo,
        n,
        ka,
        kb,
        ab,
        ldab,
        bb,
        ldbb,
        z,
        ldz,
        &mut wk,
        &mut rwk,
    )?;
    let mut wk1 = vector(&vec![R::zero(); nu]);
    (kit.sbtrd)(
        update_of(jobz),
        uplo,
        n,
        ka,
        ab,
        ldab,
        w,
        &mut e,
        z,
        ldz,
        &mut wk1,
    )?;
    let info;
    if wantz {
        let llwrk2 = (lwork.min(lwmin) as usize)
            .saturating_sub(nu + nu * nu)
            .max(1);
        let mut wmat = FortranArray::new(&vec![R::zero(); nu * nu], &[nu, nu]);
        let mut wk2 = vector(&vec![R::zero(); llwrk2]);
        info = stedc(Compz::Identity, n, w, &mut e, &mut wmat, n, &mut wk2, iwork)?;
        let prod = gemm_nn(nu, z, ldz as usize, wmat.get_data());
        copy_to_z(nu, &prod, z, ldz as usize);
    } else {
        info = (kit.sterf)(n, w, &mut e)?;
    }
    work.get_data_mut()[0] = as_r(lwmin);
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}

macro_rules! hbgvd_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $pbstf:ident, $bgst:expr, $sbtrd:ident,
     $sterf:ident, $steqr:ident, $stebz:ident, $stein:ident, $stedc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, ka: i32, kb: i32, ab: &mut FortranArray<$t>, ldab: i32,
            bb: &mut FortranArray<$t>, ldbb: i32, w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>, ldz: i32, work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>, iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = kit_of!($t, $r, $pbstf, $bgst, $sbtrd, $sterf, $steqr, $stebz, $stein);
            hbgvd(&kit, jobz, uplo, n, ka, kb, ab, ldab, bb, ldbb, w, z, ldz, work, rwork, iwork, $stedc)
        }

        /// `(lwork, lrwork, liwork)`: the minimum (and optimal) workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32, i32) {
            sbgvd_sizes(jobz, n, true)
        }
    };
}

hbgvd_wrapper!(
    /// Complex Single Precision implementation of `hbgvd`
    chbgvd,
    chbgvd_work_size,
    Complex<f32>,
    f32,
    cpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw| chbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw
    ),
    chbtrd,
    ssterf,
    csteqr,
    sstebz,
    cstein,
    cstedc
);
hbgvd_wrapper!(
    /// Complex Double Precision implementation of `hbgvd`
    zhbgvd,
    zhbgvd_work_size,
    Complex<f64>,
    f64,
    zpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw| zhbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw
    ),
    zhbtrd,
    dsterf,
    zsteqr,
    dstebz,
    zstein,
    zstedc
);

fn hbgvd<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ka: i32,
    kb: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    bb: &mut Fa<T>,
    ldbb: i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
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
    let wantz = jobz == EigJob::Vectors;
    let (lwmin, lrwmin, liwmin) = sbgvd_sizes(jobz, n, true);
    checks(n, ka, kb, ldab, ldbb, ldz, wantz, [3, 7, 9, 12, 0])?;
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = T::from_real(as_r(lwmin));
    rwork.get_data_mut()[0] = as_r(lrwmin);
    iwork.get_data_mut()[0] = liwmin;
    let (lwork, lrwork) = (work.get_data().len() as i32, rwork.get_data().len() as i32);
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(14, "WORK is too short"));
    } else if lrwork < lrwmin {
        return Err(LapackError::invalid_argument(16, "RWORK is too short"));
    } else if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(18, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    let info = (kit.pbstf)(uplo, n, kb, bb, ldbb)?;
    if info != 0 {
        return Ok(n + info);
    }
    let nu = n as usize;
    let mut e = vector(&vec![R::zero(); nu]);
    let mut wk = vector(&vec![T::zero(); 2 * nu]);
    let mut rwk = vector(&vec![R::zero(); 2 * nu]);
    (kit.bgst)(
        vect_of(jobz),
        uplo,
        n,
        ka,
        kb,
        ab,
        ldab,
        bb,
        ldbb,
        z,
        ldz,
        &mut wk,
        &mut rwk,
    )?;
    let mut wk1 = vector(&vec![T::zero(); nu]);
    (kit.sbtrd)(
        update_of(jobz),
        uplo,
        n,
        ka,
        ab,
        ldab,
        w,
        &mut e,
        z,
        ldz,
        &mut wk1,
    )?;
    let info;
    if wantz {
        let llwk2 = (lwork.min(lwmin) as usize + 1)
            .saturating_sub(1 + nu * nu)
            .max(1);
        let llrwk = (lrwork.min(lrwmin) as usize + 1)
            .saturating_sub(nu + 1)
            .max(1);
        let mut wmat = FortranArray::new(&vec![T::zero(); nu * nu], &[nu, nu]);
        let mut wk2 = vector(&vec![T::zero(); llwk2]);
        let mut rk = vector(&vec![R::zero(); llrwk]);
        info = stedc(
            Compz::Identity,
            n,
            w,
            &mut e,
            &mut wmat,
            n,
            &mut wk2,
            &mut rk,
            iwork,
        )?;
        let prod = gemm_nn(nu, z, ldz as usize, wmat.get_data());
        copy_to_z(nu, &prod, z, ldz as usize);
    } else {
        info = (kit.sterf)(n, w, &mut e)?;
    }
    work.get_data_mut()[0] = T::from_real(as_r(lwmin));
    rwork.get_data_mut()[0] = as_r(lrwmin);
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}

// ----------------------------------------------------------------- sbgvx ---

macro_rules! sbgvx_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $pbstf:ident, $bgst:expr, $sbtrd:ident,
     $sterf:ident, $steqr:ident, $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, range: EigRange, uplo: Uplo, n: i32, ka: i32, kb: i32,
            ab: &mut FortranArray<$t>, ldab: i32, bb: &mut FortranArray<$t>, ldbb: i32,
            q: &mut FortranArray<$t>, ldq: i32, vl: $r, vu: $r, il: i32, iu: i32, abstol: $r,
            m: &mut i32, w: &mut FortranArray<$r>, z: &mut FortranArray<$t>, ldz: i32,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = kit_of!($t, $r, $pbstf, $bgst, $sbtrd, $sterf, $steqr, $stebz, $stein);
            sbgvx(&kit, jobz, range, uplo, n, ka, kb, ab, ldab, bb, ldbb, q, ldq, vl, vu, il, iu, abstol, m, w, z, ldz, ifail)
        }
    };
}

sbgvx_wrapper!(
    /// Real Single Precision implementation of `sbgvx`
    ssbgvx,
    f32,
    f32,
    spbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, _rw| ssbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work
    ),
    ssbtrd,
    ssterf,
    ssteqr,
    sstebz,
    sstein
);
sbgvx_wrapper!(
    /// Real Double Precision implementation of `sbgvx`
    dsbgvx,
    f64,
    f64,
    dpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, _rw| dsbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work
    ),
    dsbtrd,
    dsterf,
    dsteqr,
    dstebz,
    dstein
);
sbgvx_wrapper!(
    /// Complex Single Precision implementation of `hbgvx`
    chbgvx,
    Complex<f32>,
    f32,
    cpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw| chbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw
    ),
    chbtrd,
    ssterf,
    csteqr,
    sstebz,
    cstein
);
sbgvx_wrapper!(
    /// Complex Double Precision implementation of `hbgvx`
    zhbgvx,
    Complex<f64>,
    f64,
    zpbstf,
    |v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw| zhbgst(
        v, u, n, ka, kb, ab, ldab, bb, ldbb, x, ldx, work, rw
    ),
    zhbtrd,
    dsterf,
    zsteqr,
    dstebz,
    zstein
);

fn sbgvx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    range: EigRange,
    uplo: Uplo,
    n: i32,
    ka: i32,
    kb: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    bb: &mut Fa<T>,
    ldbb: i32,
    q: &mut Fa<T>,
    ldq: i32,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    abstol: R,
    m_out: &mut i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    ifail: &mut Fa<i32>,
) -> Result<i32> {
    let zero = R::zero();
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if ka < 0 {
        return Err(LapackError::invalid_argument(5, "KA must be non-negative"));
    } else if kb < 0 || kb > ka {
        return Err(LapackError::invalid_argument(6, "KB must be in 0..=KA"));
    } else if ldab < ka + 1 {
        return Err(LapackError::invalid_argument(
            8,
            "LDAB must be at least KA + 1",
        ));
    } else if ldbb < kb + 1 {
        return Err(LapackError::invalid_argument(
            10,
            "LDBB must be at least KB + 1",
        ));
    } else if ldq < 1 || (wantz && ldq < n) {
        return Err(LapackError::invalid_argument(12, "LDQ is too small"));
    }
    if valeig {
        if n > 0 && vu <= vl {
            return Err(LapackError::invalid_argument(14, "VU must exceed VL"));
        }
    } else if indeig {
        if il < 1 || il > 1.max(n) {
            return Err(LapackError::invalid_argument(
                15,
                "IL must be in 1..=max(1, N)",
            ));
        }
        if iu < n.min(il) || iu > n {
            return Err(LapackError::invalid_argument(
                16,
                "IU must be in min(N, IL)..=N",
            ));
        }
    }
    if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(21, "LDZ is too small"));
    }
    *m_out = 0;
    if n == 0 {
        return Ok(0);
    }
    let info = (kit.pbstf)(uplo, n, kb, bb, ldbb)?;
    if info != 0 {
        return Ok(n + info);
    }
    let nu = n as usize;
    let mut wk = vector(&vec![T::zero(); 2 * nu]);
    let mut rwk = vector(&vec![zero; 2 * nu]);
    (kit.bgst)(
        vect_of(jobz),
        uplo,
        n,
        ka,
        kb,
        ab,
        ldab,
        bb,
        ldbb,
        q,
        ldq,
        &mut wk,
        &mut rwk,
    )?;
    let mut d = vector(&vec![zero; nu]);
    let mut e = vector(&vec![zero; nu]);
    let mut wk1 = vector(&vec![T::zero(); nu]);
    (kit.sbtrd)(
        update_of(jobz),
        uplo,
        n,
        ka,
        ab,
        ldab,
        &mut d,
        &mut e,
        q,
        ldq,
        &mut wk1,
    )?;
    let test = indeig && il == 1 && iu == n;
    let mut info = 0;
    let mut finished = false;
    if (alleig || test) && abstol <= zero {
        w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
        let mut ee = vector(&e.get_data()[..nu - 1]);
        if !wantz {
            info = (kit.sterf)(n, w, &mut ee)?;
        } else {
            let (ldqu, ldzu) = (ldq as usize, ldz as usize);
            for j in 0..nu {
                z.get_data_mut()[j * ldzu..j * ldzu + nu]
                    .copy_from_slice(&q.get_data()[j * ldqu..j * ldqu + nu]);
            }
            let mut ework = vector(&vec![zero; (2 * nu).saturating_sub(2).max(1)]);
            info = (kit.steqr)(Compz::Update, n, w, &mut ee, z, ldz, &mut ework)?;
            if info == 0 {
                for v in &mut ifail.get_data_mut()[..nu] {
                    *v = 0;
                }
            }
        }
        if info == 0 {
            *m_out = n;
            finished = true;
        } else {
            info = 0;
        }
    }
    let mut iblock = FortranArray::new(&vec![0i32; nu], &[nu]);
    if !finished {
        let order = if wantz {
            EigOrder::Block
        } else {
            EigOrder::Entire
        };
        let mut isplit = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut wkr = vector(&vec![zero; 4 * nu]);
        let mut iw = FortranArray::new(&vec![0i32; 3 * nu], &[3 * nu]);
        let (mut nsplit, mut m) = (0, 0);
        let iinfo = (kit.stebz)(
            range,
            order,
            n,
            vl,
            vu,
            il,
            iu,
            abstol,
            &d,
            &e,
            &mut m,
            &mut nsplit,
            w,
            &mut iblock,
            &mut isplit,
            &mut wkr,
            &mut iw,
        )?;
        *m_out = m;
        let mut skip = false;
        if iinfo != 0 {
            info = 2 * n + iinfo;
            if iinfo != 1 {
                skip = true;
            }
        }
        if wantz && !skip {
            let mut swork = vector(&vec![zero; 5 * nu]);
            let mut siw = FortranArray::new(&vec![0i32; nu], &[nu]);
            let iinfo2 = (kit.stein)(
                n, &d, &e, m, w, &iblock, &isplit, z, ldz, &mut swork, &mut siw, ifail,
            )?;
            if iinfo2 != 0 && info == 0 {
                info = iinfo2;
            }
            let (ldqu, ldzu) = (ldq as usize, ldz as usize);
            let qm = {
                let mut v = Vec::with_capacity(nu * nu);
                for j in 0..nu {
                    v.extend_from_slice(&q.get_data()[j * ldqu..j * ldqu + nu]);
                }
                FortranArray::new(&v, &[nu, nu])
            };
            for j in 0..m as usize {
                let col: Vec<T> = z.get_data()[j * ldzu..j * ldzu + nu].to_vec();
                let x = FortranArray::new(&col, &[nu]);
                let mut y = FortranArray::new(&vec![T::zero(); nu], &[nu]);
                gemv(
                    Trans::NoTranspose,
                    n,
                    n,
                    T::one(),
                    &qm,
                    n,
                    &x,
                    1,
                    T::zero(),
                    &mut y,
                    1,
                )?;
                z.get_data_mut()[j * ldzu..j * ldzu + nu].copy_from_slice(y.get_data());
            }
        }
    }
    if wantz {
        let m = *m_out as usize;
        let ldzu = ldz as usize;
        for j in 1..m {
            let mut i = 0usize;
            let mut tmp1 = w.get_data()[j - 1];
            for jj in (j + 1)..=m {
                if w.get_data()[jj - 1] < tmp1 {
                    i = jj;
                    tmp1 = w.get_data()[jj - 1];
                }
            }
            if i != 0 {
                iblock.get_data_mut().swap(i - 1, j - 1);
                let wd = w.get_data_mut();
                wd[i - 1] = wd[j - 1];
                wd[j - 1] = tmp1;
                let zd = z.get_data_mut();
                for r in 0..nu {
                    zd.swap(r + (i - 1) * ldzu, r + (j - 1) * ldzu);
                }
                if info != 0 {
                    ifail.get_data_mut().swap(i - 1, j - 1);
                }
            }
        }
    }
    Ok(info)
}
