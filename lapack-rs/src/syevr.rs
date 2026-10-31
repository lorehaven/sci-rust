//! Selected eigenvalues and eigenvectors of a symmetric (Hermitian) matrix
//! by MRRR: `syevr` (real) and `heevr` (complex).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces the matrix to tridiagonal form, then computes the eigenvalues
//! (all of them by `sterf`/`stemr`, selected ones by `stebz`/`stein`) and
//! back-transforms the eigenvectors by `ormtr` (`unmtr`).
//!
//! # Arguments
//! See the reference documentation. `lwork` and `liwork` (and `lrwork` for
//! the complex forms) are the lengths of the arrays; `*_work_size` returns
//! `(lwork, liwork)` (`(lwork, lrwork, liwork)` for the complex forms) the
//! routine performs best with. The minimum `lwork` is `26*n` (`2*n`), so the
//! blocked kernels run with the same workspace as the reference.
//!
//! # Errors
//! Validates the arguments with the reference's `INFO` numbers.
//!
//! # Returns
//! `Ok(0)` on success; otherwise the `info` of the failing kernel.

#![allow(
    clippy::assign_op_pattern,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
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
use crate::lansy::{clansy, dlansy, slansy, zlansy};
use crate::options::{EigJob, EigOrder, EigRange, Norm, Side, Trans, Uplo};
use crate::ormtr::{cunmtr, dormtr, sormtr, zunmtr};
use crate::roundup_lwork::sroundup_lwork;
use crate::stebz::{dstebz, sstebz};
use crate::stein::{cstein, dstein, sstein, zstein};
use crate::stemr::{cstemr, dstemr, sstemr, zstemr};
use crate::sterf::{dsterf, ssterf};
use crate::sytrd::{chetrd, dsytrd, ssytrd, zhetrd};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: RealScalar> {
    complex: bool,
    names: (&'static str, &'static str),
    safmin: R,
    eps: R,
    /// `LWORK` value stored in `work[1]` (single precision rounds up).
    roundup: fn(i32) -> R,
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
    stemr: fn(
        EigJob,
        EigRange,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        R,
        R,
        i32,
        i32,
        &mut i32,
        &mut Fa<R>,
        &mut Fa<T>,
        i32,
        i32,
        &mut Fa<i32>,
        &mut bool,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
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
}

fn single_roundup(x: i32) -> f32 {
    sroundup_lwork(x)
}
fn double_roundup(x: i32) -> f64 {
    f64::from(x)
}

macro_rules! syevr_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $nm:expr, $roundup:ident,
     $sytrd:ident, $ormtr:ident, $sterf:ident, $stemr:ident, $stebz:ident, $stein:ident,
     $lan:ident) => {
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
            isuppz: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $t> {
                complex: false,
                names: $nm,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                roundup: $roundup,
                sytrd: $sytrd,
                ormtr: $ormtr,
                sterf: $sterf,
                stemr: $stemr,
                stebz: $stebz,
                stein: $stein,
                lan: $lan,
            };
            let mut rwork = FortranArray::new(&[0.0 as $t], &[1]);
            syevr(
                jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work,
                &mut rwork, iwork, &kit,
            )
        }

        /// The `(lwork, liwork)` this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> (i32, i32) {
            let (lwkopt, _, liwmin) = sizes(uplo, n, false, $nm);
            (lwkopt, liwmin)
        }
    };
}

macro_rules! syevr_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lamch:ident, $nm:expr,
     $roundup:ident, $sytrd:ident, $ormtr:ident, $sterf:ident, $stemr:ident, $stebz:ident,
     $stein:ident, $lan:ident) => {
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
            isuppz: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                complex: true,
                names: $nm,
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                roundup: $roundup,
                sytrd: $sytrd,
                ormtr: $ormtr,
                sterf: $sterf,
                stemr: $stemr,
                stebz: $stebz,
                stein: $stein,
                lan: $lan,
            };
            syevr(
                jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work,
                rwork, iwork, &kit,
            )
        }

        /// The `(lwork, lrwork, liwork)` this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> (i32, i32, i32) {
            sizes(uplo, n, true, $nm)
        }
    };
}

syevr_real!(
    /// Real Single Precision implementation of `syevr`
    ssyevr,
    ssyevr_work_size,
    f32,
    slamch,
    ("SSYTRD", "SORMTR"),
    single_roundup,
    ssytrd,
    sormtr,
    ssterf,
    sstemr,
    sstebz,
    sstein,
    slansy
);
syevr_real!(
    /// Real Double Precision implementation of `syevr`
    dsyevr,
    dsyevr_work_size,
    f64,
    dlamch,
    ("DSYTRD", "DORMTR"),
    double_roundup,
    dsytrd,
    dormtr,
    dsterf,
    dstemr,
    dstebz,
    dstein,
    dlansy
);
// The reference calls `CLANSY`/`ZLANSY` (not the Hermitian norm) here.
syevr_complex!(
    /// Complex Single Precision implementation of `heevr`
    cheevr,
    cheevr_work_size,
    Complex<f32>,
    f32,
    slamch,
    ("CHETRD", "CUNMTR"),
    single_roundup,
    chetrd,
    cunmtr,
    ssterf,
    cstemr,
    sstebz,
    cstein,
    clansy
);
syevr_complex!(
    /// Complex Double Precision implementation of `heevr`
    zheevr,
    zheevr_work_size,
    Complex<f64>,
    f64,
    dlamch,
    ("ZHETRD", "ZUNMTR"),
    double_roundup,
    zhetrd,
    zunmtr,
    dsterf,
    zstemr,
    dstebz,
    zstein,
    zlansy
);

/// `(lwkopt, lrwmin, liwmin)`.
fn sizes(uplo: Uplo, n: i32, complex: bool, names: (&str, &str)) -> (i32, i32, i32) {
    let (lwmin, lrwmin, liwmin) = if n <= 1 {
        (1, 1, 1)
    } else if complex {
        (2 * n, 24 * n, 10 * n)
    } else {
        (26 * n, 0, 10 * n)
    };
    let u = uplo.to_char().to_string();
    let nb = ilaenv(1, names.0, &u, n, -1, -1, -1).max(ilaenv(1, names.1, &u, n, -1, -1, -1));
    ((nb + 1).saturating_mul(n).max(lwmin), lrwmin, liwmin)
}

fn syevr<T, R>(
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
    isuppz: &mut Fa<i32>,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<T, R>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let lower = uplo == Uplo::Lower;
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    let lwork = work.get_data().len() as i32;
    let lrwork = rwork.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    let ieeeok = ilaenv(10, kit.names.0, "N", 1, 2, 3, 4) == 1;
    let (lwmin, lrwmin, liwmin) = if n <= 1 {
        (1, 1, 1)
    } else if kit.complex {
        (2 * n, 24 * n, 10 * n)
    } else {
        (26 * n, 0, 10 * n)
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, N)",
        ));
    } else if valeig && n > 0 && vu <= vl {
        return Err(LapackError::invalid_argument(8, "VU must exceed VL"));
    } else if indeig && (il < 1 || il > 1.max(n)) {
        return Err(LapackError::invalid_argument(
            9,
            "IL must be in 1..=max(1, N)",
        ));
    } else if indeig && (iu < n.min(il) || iu > n) {
        return Err(LapackError::invalid_argument(
            10,
            "IU must be in min(N, IL)..=N",
        ));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(15, "LDZ is too small"));
    }
    let (_, _, _) = (0, 0, 0);
    let (lwkopt, _, _) = sizes(uplo, n, kit.complex, kit.names);
    let as_t = |x: R| T::from_real(x);
    let ru = kit.roundup;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(18, "LWORK is too small"));
    }
    if kit.complex {
        if lrwork < lrwmin {
            return Err(LapackError::invalid_argument(20, "LRWORK is too small"));
        }
        if liwork < liwmin {
            return Err(LapackError::invalid_argument(22, "LIWORK is too small"));
        }
    } else if liwork < liwmin {
        return Err(LapackError::invalid_argument(20, "LIWORK is too small"));
    }
    work.get_data_mut()[0] = as_t(ru(lwkopt));
    if kit.complex {
        rwork.get_data_mut()[0] = ru(lrwmin);
    }
    iwork.get_data_mut()[0] = liwmin;
    *m_out = 0;
    if n == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(0);
    }
    let nu = n as usize;
    if n == 1 {
        // The single precision reference stores 26 here.
        work.get_data_mut()[0] = if !kit.complex && std::mem::size_of::<R>() == 4 {
            as_t(R::from(26.0).expect("c"))
        } else {
            T::one()
        };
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
            isuppz.get_data_mut()[0] = 1;
            isuppz.get_data_mut()[1] = 1;
        }
        return Ok(0);
    }

    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt().min(one / kit.safmin.sqrt().sqrt());
    let mut iscale = false;
    let mut sigma = one;
    let mut abstll = abstol;
    let (mut vll, mut vuu) = (zero, zero);
    if valeig {
        vll = vl;
        vuu = vu;
    }
    let mut dum = FortranArray::new(&vec![zero; nu.max(1)], &[nu.max(1)]);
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

    // Workspace lengths as the reference's partitioning of WORK / RWORK.
    let indwk = if kit.complex { nu + 1 } else { 5 * nu + 1 };
    let llwork = (lwork as usize + 1).saturating_sub(indwk).max(1);
    let indwkn = if kit.complex { nu + 1 } else { 2 * nu + 1 };
    let llwrkn = (lwork as usize + 1).saturating_sub(indwkn).max(1);

    let mut d = vector(&vec![zero; nu]);
    let mut e = vector(&vec![zero; nu]);
    let mut tau = vector(&vec![T::zero(); nu]);
    let mut wrk = vector(&vec![T::zero(); llwork]);
    (kit.sytrd)(uplo, n, a, lda, &mut d, &mut e, &mut tau, &mut wrk)?;

    let mut info = 0;
    let mut finished = false;
    let mut m = 0;
    if (alleig || (indeig && il == 1 && iu == n)) && ieeeok {
        if !wantz {
            w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
            let mut ee = vector(&e.get_data()[..nu - 1]);
            info = (kit.sterf)(n, w, &mut ee)?;
        } else {
            // `stemr` uses `E(2)` as a scratch element when `n = 2`; in the
            // reference that is the first element of the workspace behind `E`.
            let mut ee = vector(&e.get_data()[..nu]);
            ee.get_data_mut()[nu - 1] = zero;
            let mut dd = vector(&d.get_data()[..nu]);
            let mut tryrac = abstol <= two * R::from(n).expect("fits") * kit.eps;
            let mut swork = vector(&vec![zero; 18 * nu]);
            let mut siwork = FortranArray::new(&vec![0i32; 10 * nu], &[10 * nu]);
            info = (kit.stemr)(
                jobz,
                EigRange::All,
                n,
                &mut dd,
                &mut ee,
                vl,
                vu,
                il,
                iu,
                &mut m,
                w,
                z,
                ldz,
                n,
                isuppz,
                &mut tryrac,
                &mut swork,
                &mut siwork,
            )?;
            if wantz && info == 0 {
                let mut wo = vector(&vec![T::zero(); llwrkn]);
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
        if info == 0 {
            m = n;
            finished = true;
        } else {
            info = 0;
        }
    }

    if !finished {
        let order = if wantz {
            EigOrder::Block
        } else {
            EigOrder::Entire
        };
        let mut iblock = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut isplit = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut ifail = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut wk = vector(&vec![zero; 4 * nu]);
        let mut iw = FortranArray::new(&vec![0i32; 3 * nu], &[3 * nu]);
        let mut nsplit = 0;
        info = (kit.stebz)(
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
        if wantz {
            let mut swork = vector(&vec![zero; 5 * nu]);
            let mut siw = FortranArray::new(&vec![0i32; nu], &[nu]);
            info = (kit.stein)(
                n, &d, &e, m, w, &iblock, &isplit, z, ldz, &mut swork, &mut siw, &mut ifail,
            )?;
            let mut wo = vector(&vec![T::zero(); llwrkn]);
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

    if iscale {
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..m.max(0) as usize] {
            *v = alpha * *v;
        }
    }
    if wantz {
        let mu = m as usize;
        let ldzu = ldz as usize;
        for j in 1..mu {
            let mut i = 0usize;
            let mut tmp1 = w.get_data()[j - 1];
            for jj in (j + 1)..=mu {
                if w.get_data()[jj - 1] < tmp1 {
                    i = jj;
                    tmp1 = w.get_data()[jj - 1];
                }
            }
            if i != 0 {
                let wd = w.get_data_mut();
                wd[i - 1] = wd[j - 1];
                wd[j - 1] = tmp1;
                let zd = z.get_data_mut();
                for r in 0..nu {
                    zd.swap(r + (i - 1) * ldzu, r + (j - 1) * ldzu);
                }
            }
        }
    }
    *m_out = m;
    work.get_data_mut()[0] = as_t(ru(lwkopt));
    if kit.complex {
        rwork.get_data_mut()[0] = ru(lrwmin);
    }
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}
