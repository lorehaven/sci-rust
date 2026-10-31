//! Computes selected eigenvalues and, optionally, eigenvectors of a real
//! symmetric (complex Hermitian) matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `syevx` computes selected eigenvalues, and optionally eigenvectors, of a
//! real symmetric matrix `A`: all of them, those in the half-open interval
//! `(vl, vu]`, or the `il`-th through `iu`-th. `A` is reduced to tridiagonal
//! form ([`crate::sytrd`]); the eigenvalues are found by [`crate::sterf`] /
//! [`crate::steqr`] (when all are wanted with `abstol <= 0`) or by bisection
//! ([`crate::stebz`]); eigenvectors by inverse iteration ([`crate::stein`])
//! and back-transformed with [`crate::ormtr`]. The complex counterpart
//! `heevx` does the same for a Hermitian matrix.
//!
//! The real forms are `ssyevx`/`dsyevx`; the complex ones `cheevx`/`zheevx`
//! (which take an extra real workspace `rwork`).
//!
//! # Arguments
//! - `jobz`: [`EigJob::NoVectors`] or [`EigJob::Vectors`].
//! - `range`: [`EigRange`].
//! - `uplo`: Which triangle of `A` is stored.
//! - `n`, `a`, `lda`: The matrix (destroyed on exit).
//! - `vl`, `vu`: Interval bounds (`range = Value`, `vl < vu`).
//! - `il`, `iu`: Index bounds (`range = Index`).
//! - `abstol`: Absolute error tolerance for the eigenvalues; `<= 0` selects
//!   `eps * |T|`. Twice the underflow threshold gives the most accurate
//!   eigenvalues.
//! - `m`: `[out]` the number of eigenvalues found.
//! - `w`: `[out]` the eigenvalues in ascending order.
//! - `z`, `ldz`: `[out]` the eigenvectors (when requested), `n` by `m`.
//! - `work`: Workspace; its length is the reference's `LWORK`, at least
//!   `max(1, 8n)` (real) or `max(1, 2n)` (complex); `*_work_size` gives the
//!   optimum. `work(1)` holds the optimal length on exit.
//! - `rwork` (complex): real workspace, dimension `7n`.
//! - `iwork`: integer workspace, dimension `5n`.
//! - `ifail`: `[out]` indices of eigenvectors that failed to converge.
//!
//! # Errors
//! Validates `n` (4), `lda` (6), `vu` (8), `il` (9), `iu` (10), `ldz` (15),
//! `work` (16) and, for `n > 1`, `iwork` (and `rwork`).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0`: `i` eigenvectors failed to
//! converge (see `ifail`), or `n + k` for a `stebz` failure code `k`.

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
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhe::{clanhe, zlanhe};
use crate::lansy::{dlansy, slansy};
use crate::options::{Compz, EigJob, EigOrder, EigRange, Norm, Side, Trans, Uplo};
use crate::orgtr::{cungtr, dorgtr, sorgtr, zungtr};
use crate::ormtr::{cunmtr, dormtr, sormtr, zunmtr};
use crate::stebz::{dstebz, sstebz};
use crate::stein::{cstein, dstein, sstein, zstein};
use crate::steqr::{csteqr, dsteqr, ssteqr, zsteqr};
use crate::sterf::{dsterf, ssterf};
use crate::sytrd::{chetrd, dsytrd, ssytrd, zhetrd};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: RealScalar> {
    complex: bool,
    names: (&'static str, &'static str),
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
    orgtr: fn(Uplo, i32, &mut Fa<T>, i32, &Fa<T>, &mut Fa<T>) -> Result<()>,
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
    lan: fn(Norm, Uplo, i32, &Fa<T>, i32, &mut Fa<R>) -> R,
    lacpy: fn(Option<Uplo>, i32, i32, &Fa<T>, i32, &mut Fa<T>, i32),
}

macro_rules! syevx_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $nm:expr, $sytrd:ident,
     $orgtr:ident, $ormtr:ident, $sterf:ident, $steqr:ident, $stebz:ident, $stein:ident,
     $lan:ident, $lacpy:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob,
            range: EigRange,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            vl: $t,
            vu: $t,
            il: i32,
            iu: i32,
            abstol: $t,
            m: &mut i32,
            w: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $t> {
                complex: false,
                names: $nm,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sytrd: $sytrd,
                orgtr: $orgtr,
                ormtr: $ormtr,
                sterf: $sterf,
                steqr: $steqr,
                stebz: $stebz,
                stein: $stein,
                lan: $lan,
                lacpy: $lacpy,
            };
            let mut rwork = FortranArray::new(&[0.0 as $t], &[1]);
            syevx(
                jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, work,
                &mut rwork, iwork, ifail, &kit,
            )
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> i32 {
            lwkopt(uplo, n, false, $nm)
        }
    };
}
macro_rules! syevx_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lamch:ident, $nm:expr, $sytrd:ident,
     $orgtr:ident, $ormtr:ident, $sterf:ident, $steqr:ident, $stebz:ident, $stein:ident,
     $lan:ident, $lacpy:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob,
            range: EigRange,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            vl: $r,
            vu: $r,
            il: i32,
            iu: i32,
            abstol: $r,
            m: &mut i32,
            w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                complex: true,
                names: $nm,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sytrd: $sytrd,
                orgtr: $orgtr,
                ormtr: $ormtr,
                sterf: $sterf,
                steqr: $steqr,
                stebz: $stebz,
                stein: $stein,
                lan: $lan,
                lacpy: $lacpy,
            };
            syevx(
                jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, work, rwork,
                iwork, ifail, &kit,
            )
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> i32 {
            lwkopt(uplo, n, true, $nm)
        }
    };
}

syevx_real!(
    /// Real Single Precision implementation of `syevx`
    ssyevx,
    ssyevx_work_size,
    f32,
    slamch,
    ("SSYTRD", "SORMTR"),
    ssytrd,
    sorgtr,
    sormtr,
    ssterf,
    ssteqr,
    sstebz,
    sstein,
    slansy,
    slacpy
);
syevx_real!(
    /// Real Double Precision implementation of `syevx`
    dsyevx,
    dsyevx_work_size,
    f64,
    dlamch,
    ("DSYTRD", "DORMTR"),
    dsytrd,
    dorgtr,
    dormtr,
    dsterf,
    dsteqr,
    dstebz,
    dstein,
    dlansy,
    dlacpy
);
syevx_complex!(
    /// Complex Single Precision implementation of `heevx`
    cheevx,
    cheevx_work_size,
    Complex<f32>,
    f32,
    slamch,
    ("CHETRD", "CUNMTR"),
    chetrd,
    cungtr,
    cunmtr,
    ssterf,
    csteqr,
    sstebz,
    cstein,
    clanhe,
    clacpy
);
syevx_complex!(
    /// Complex Double Precision implementation of `heevx`
    zheevx,
    zheevx_work_size,
    Complex<f64>,
    f64,
    dlamch,
    ("ZHETRD", "ZUNMTR"),
    zhetrd,
    zungtr,
    zunmtr,
    dsterf,
    zsteqr,
    dstebz,
    zstein,
    zlanhe,
    zlacpy
);

fn lwkopt(uplo: Uplo, n: i32, complex: bool, names: (&str, &str)) -> i32 {
    if n <= 1 {
        return 1;
    }
    let u = uplo.to_char().to_string();
    let nb = ilaenv(1, names.0, &u, n, -1, -1, -1).max(ilaenv(1, names.1, &u, n, -1, -1, -1));
    if complex {
        1.max((nb + 1) * n)
    } else {
        (8 * n).max((nb + 3) * n)
    }
}

fn syevx<T, R>(
    jobz: EigJob,
    range: EigRange,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    abstol: R,
    m_out: &mut i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    ifail: &mut Fa<i32>,
    kit: &Kit<T, R>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (zero, one) = (R::zero(), R::one());
    let lower = uplo == Uplo::Lower;
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, N)",
        ));
    }
    if valeig {
        if n > 0 && vu <= vl {
            return Err(LapackError::invalid_argument(8, "VU must exceed VL"));
        }
    } else if indeig {
        if il < 1 || il > 1.max(n) {
            return Err(LapackError::invalid_argument(
                9,
                "IL must be in 1..=max(1, N)",
            ));
        }
        if iu < n.min(il) || iu > n {
            return Err(LapackError::invalid_argument(
                10,
                "IU must be in min(N, IL)..=N",
            ));
        }
    }
    if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(15, "LDZ is too small"));
    }
    let (lwkmin, lwkopt) = if n <= 1 {
        (1, 1)
    } else {
        (
            if kit.complex { 2 * n } else { 8 * n },
            lwkopt(uplo, n, kit.complex, kit.names),
        )
    };
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    work.get_data_mut()[0] = as_t(lwkopt);
    if lwork < lwkmin {
        return Err(LapackError::invalid_argument(
            16,
            "WORK is shorter than the minimum workspace",
        ));
    }
    *m_out = 0;
    if n == 0 {
        work.get_data_mut()[0] = as_t(lwkopt);
        return Ok(0);
    }
    let nu = n as usize;
    if nu == 1 {
        let a11 = a.get_data()[0].real_part();
        if alleig || indeig {
            *m_out = 1;
            w.get_data_mut()[0] = a11;
        } else if vl < a11 && vu >= a11 {
            *m_out = 1;
            w.get_data_mut()[0] = a11;
        }
        if wantz {
            z.get_data_mut()[0] = T::one();
        }
        work.get_data_mut()[0] = as_t(lwkopt);
        return Ok(0);
    }
    if iwork.get_data().len() < 5 * nu {
        return Err(LapackError::invalid_argument(
            if kit.complex { 18 } else { 17 },
            "IWORK needs 5*N elements",
        ));
    }
    if kit.complex && rwork.get_data().len() < 7 * nu {
        return Err(LapackError::invalid_argument(
            17,
            "RWORK needs 7*N elements",
        ));
    }

    // Get machine constants.
    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt().min(one / kit.safmin.sqrt().sqrt());

    // Scale matrix to allowable range, if necessary.
    let mut iscale = false;
    let mut sigma = one;
    let mut abstll = abstol;
    let (mut vll, mut vuu) = (zero, zero);
    if valeig {
        vll = vl;
        vuu = vu;
    }
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, a, lda, &mut dum);
    if anrm > zero && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        // An infinite norm gives sigma = 0: leave such a matrix unscaled.
        sigma = rmax / anrm;
        if sigma > zero {
            iscale = true;
        }
    }
    if iscale {
        let ldau = lda as usize;
        let ad = a.get_data_mut();
        for j in 0..nu {
            let (lo, hi) = if lower { (j, nu) } else { (0, j + 1) };
            for i in lo..hi {
                ad[i + j * ldau] = ad[i + j * ldau].scale_real(sigma);
            }
        }
        if abstol > zero {
            abstll = abstol * sigma;
        }
        if valeig {
            vll = vl * sigma;
            vuu = vu * sigma;
        }
    }

    // Call SSYTRD to reduce symmetric matrix to tridiagonal form.
    let mut d = vector(&vec![zero; nu]);
    let mut e = vector(&vec![zero; nu]);
    let mut tau = vector(&vec![T::zero(); nu]);
    let indwrk = if kit.complex { nu } else { 3 * nu };
    let llwork = (lwork as usize).saturating_sub(indwrk).max(1);
    let mut wrk = vector(&vec![T::zero(); llwork]);
    (kit.sytrd)(uplo, n, a, lda, &mut d, &mut e, &mut tau, &mut wrk)?;

    // If all eigenvalues are desired and ABSTOL is less than or equal to
    // zero, then call SSTERF or SORGTR and SSTEQR.
    let test = indeig && il == 1 && iu == n;
    let mut info = 0;
    let mut finished = false;
    if (alleig || test) && abstol <= zero {
        w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
        let mut ee = vector(&e.get_data()[..nu - 1]);
        if !wantz {
            info = (kit.sterf)(n, w, &mut ee)?;
        } else {
            (kit.lacpy)(None, n, n, a, lda, z, ldz);
            let mut wo = vector(&vec![T::zero(); llwork]);
            (kit.orgtr)(uplo, n, z, ldz, &tau, &mut wo)?;
            let mut ework = vector(&vec![zero; (2 * nu - 2).max(1)]);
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

    // Otherwise, call SSTEBZ and, if eigenvectors are desired, SSTEIN.
    let mut iblock = FortranArray::new(&vec![0i32; nu], &[nu]);
    if !finished {
        let order = if wantz {
            EigOrder::Block
        } else {
            EigOrder::Entire
        };
        let mut isplit = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut wk = vector(&vec![zero; 4 * nu]);
        let mut iw = FortranArray::new(&vec![0i32; 3 * nu], &[3 * nu]);
        let mut nsplit = 0;
        let mut m = 0;
        let iinfo = (kit.stebz)(
            range,
            order,
            n,
            vll,
            vuu,
            il,
            iu,
            abstll,
            &d,
            &e,
            &mut m,
            &mut nsplit,
            w,
            &mut iblock,
            &mut isplit,
            &mut wk,
            &mut iw,
        )?;
        *m_out = m;
        let mut skip = false;
        if iinfo != 0 {
            info = n + iinfo;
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
            // Apply orthogonal matrix used in reduction to tridiagonal form
            // to eigenvectors returned by SSTEIN.
            let mut wo = vector(&vec![T::zero(); llwork.max(nu)]);
            (kit.ormtr)(
                Side::Left,
                uplo,
                Trans::NoTranspose,
                n,
                m,
                a,
                lda,
                &tau,
                z,
                ldz,
                &mut wo,
            )?;
        }
    }

    // If matrix was scaled, then rescale eigenvalues appropriately.
    if iscale {
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..(*m_out).max(0) as usize] {
            *v = alpha * *v;
        }
    }

    // If eigenvectors are desired, then ensure that they are in order. If
    // they are not, they are sorted, and the corresponding eigenvalues and
    // ifail entries are swapped too.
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
                let ibd = iblock.get_data_mut();
                ibd.swap(i - 1, j - 1);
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
    work.get_data_mut()[0] = as_t(lwkopt);
    Ok(info)
}
