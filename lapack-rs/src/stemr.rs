//! Eigenvalues and eigenvectors of a symmetric tridiagonal matrix by MRRR:
//! `stemr` (s/d real, c/z complex `Z`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `stemr` computes selected eigenvalues and, optionally, eigenvectors of a
//! real symmetric tridiagonal matrix `T` with the algorithm of Multiple
//! Relatively Robust Representations. For the complex forms the eigenvectors
//! (real) are stored in a complex `Z`.
//!
//! # Arguments
//! See the reference documentation. `lwork` and `liwork` are `work.len()` and
//! `iwork.len()`; `*_work_size` gives the minimal lengths. `nzc = -1` is the
//! `Z` query: the number of columns needed is stored in `z[1,1]`.
//! `tryrac` is in/out, as in the reference.
//!
//! # Errors
//! Validates the arguments with the reference's `INFO` numbers (`-3`, `-7`,
//! `-8`, `-9`, `-13`, `-14`, `-17`, `-19`).
//!
//! # Returns
//! `Ok(0)` on success; `10 + |i|` / `20 + |i|` if `larre` / `larrv` failed
//! with `i`; `3` if sorting failed.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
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
    clippy::useless_let_if_seq,
    unused_assignments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::lae2::lae2;
use crate::laev2::laev2;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::larr::{dlarrc, dlarrj, dlarrr, slarrc, slarrj, slarrr};
use crate::larre::{dlarre, put, slarre, sub};
use crate::larrv::{clarrv, dlarrv, slarrv, zlarrv};
use crate::lasrt::{dlasrt, slasrt};
use crate::options::{EigJob, EigRange, Norm, SortOrder};

type Fa<T> = FortranArray<T>;

type Larrc<R> = fn(char, i32, R, R, &Fa<R>, &Fa<R>, R, &mut i32, &mut i32, &mut i32) -> i32;
type Larrj<R> = fn(
    i32,
    &Fa<R>,
    &Fa<R>,
    i32,
    i32,
    R,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<i32>,
    R,
    R,
) -> i32;
type Larrr<R> = fn(i32, &Fa<R>, &Fa<R>) -> i32;
type Lanst<R> = fn(Norm, i32, &Fa<R>, &Fa<R>) -> R;
type Lasrt<R> = fn(SortOrder, i32, &mut Fa<R>) -> Result<()>;
type Larre<R> = fn(
    EigRange,
    i32,
    &mut R,
    &mut R,
    i32,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    R,
    R,
    R,
    &mut i32,
    &mut Fa<i32>,
    &mut i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<i32>,
    &mut Fa<i32>,
    &mut Fa<R>,
    &mut R,
    &mut Fa<R>,
    &mut Fa<i32>,
) -> Result<i32>;
type Larrv<T, R> = fn(
    i32,
    R,
    R,
    &mut Fa<R>,
    &mut Fa<R>,
    R,
    &Fa<i32>,
    i32,
    i32,
    i32,
    R,
    &mut R,
    &mut R,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    &Fa<i32>,
    &Fa<i32>,
    &Fa<R>,
    &mut Fa<T>,
    i32,
    &mut Fa<i32>,
    &mut Fa<R>,
    &mut Fa<i32>,
) -> Result<i32>;

pub(crate) struct Kit<T: Number, R: RealScalar> {
    pub eps: R,
    pub safmin: R,
    pub minrgp: R,
    /// `RTOL1` when eigenvectors are wanted.
    pub rtol1_z: R,
    pub larrc: Larrc<R>,
    pub larre: Larre<R>,
    pub larrv: Larrv<T, R>,
    pub larrj: Larrj<R>,
    pub larrr: Larrr<R>,
    pub lanst: Lanst<R>,
    pub lasrt: Lasrt<R>,
}

macro_rules! stemr_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lam:ident, $larrc:ident,
     $larre:ident, $larrv:ident, $larrj:ident, $larrr:ident, $lanst:ident, $lasrt:ident,
     $minrgp:expr, $rtol1:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob,
            range: EigRange,
            n: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            vl: $r,
            vu: $r,
            il: i32,
            iu: i32,
            m: &mut i32,
            w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            nzc: i32,
            isuppz: &mut FortranArray<i32>,
            tryrac: &mut bool,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let eps = $lam(MachineParam::Precision);
            let kit = Kit::<$t, $r> {
                eps,
                safmin: $lam(MachineParam::SafeMin),
                minrgp: $minrgp,
                rtol1_z: $rtol1(eps),
                larrc: $larrc,
                larre: $larre,
                larrv: $larrv,
                larrj: $larrj,
                larrr: $larrr,
                lanst: $lanst,
                lasrt: $lasrt,
            };
            stemr(
                jobz, range, n, d, e, vl, vu, il, iu, m, w, z, ldz, nzc, isuppz, tryrac, work,
                iwork, &kit,
            )
        }

        /// The minimal `(lwork, liwork)` for this routine.
        #[must_use]
        pub const fn $size(jobz: EigJob, n: i32) -> (i32, i32) {
            match jobz {
                EigJob::Vectors => (18 * n, 10 * n),
                EigJob::NoVectors => (12 * n, 8 * n),
            }
        }
    };
}

stemr_wrapper!(
    /// Real Single Precision implementation of stemr
    sstemr,
    sstemr_work_size,
    f32,
    f32,
    slamch,
    slarrc,
    slarre,
    slarrv,
    slarrj,
    slarrr,
    slanst,
    slasrt,
    3.0e-3_f32,
    |eps: f32| (eps.sqrt() * 5.0e-2_f32).max(4.0 * eps)
);
stemr_wrapper!(
    /// Real Double Precision implementation of stemr
    dstemr,
    dstemr_work_size,
    f64,
    f64,
    dlamch,
    dlarrc,
    dlarre,
    dlarrv,
    dlarrj,
    dlarrr,
    dlanst,
    dlasrt,
    1.0e-3_f64,
    |eps: f64| eps.sqrt()
);
stemr_wrapper!(
    /// Complex Single Precision implementation of stemr
    cstemr,
    cstemr_work_size,
    Complex<f32>,
    f32,
    slamch,
    slarrc,
    slarre,
    clarrv,
    slarrj,
    slarrr,
    slanst,
    slasrt,
    3.0e-3_f32,
    |eps: f32| (eps.sqrt() * 5.0e-2_f32).max(4.0 * eps)
);
stemr_wrapper!(
    /// Complex Double Precision implementation of stemr
    zstemr,
    zstemr_work_size,
    Complex<f64>,
    f64,
    dlamch,
    dlarrc,
    dlarre,
    zlarrv,
    dlarrj,
    dlarrr,
    dlanst,
    dlasrt,
    1.0e-3_f64,
    |eps: f64| eps.sqrt()
);

pub(crate) fn stemr<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobz: EigJob,
    range: EigRange,
    n: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    m: &mut i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    nzc: i32,
    isuppz: &mut Fa<i32>,
    tryrac: &mut bool,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<T, R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let four = R::from(4.0).expect("c");
    let (eps, safmin) = (kit.eps, kit.safmin);
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    let zquery = nzc == -1;
    let lwork = work.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    let (lwmin, liwmin) = if wantz {
        (18 * n, 10 * n)
    } else {
        (12 * n, 8 * n)
    };
    let (mut wl, mut wu) = (zero, zero);
    let (mut iil, mut iiu) = (0, 0);
    let mut nsplit = 0;
    if valeig {
        wl = vl;
        wu = vu;
    } else if indeig {
        iil = il;
        iiu = iu;
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if valeig && n > 0 && wu <= wl {
        return Err(LapackError::invalid_argument(
            7,
            "VU must be greater than VL",
        ));
    } else if indeig && (iil < 1 || iil > n) {
        return Err(LapackError::invalid_argument(8, "IL must be in 1..=N"));
    } else if indeig && (iiu < iil || iiu > n) {
        return Err(LapackError::invalid_argument(9, "IU must be in IL..=N"));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(13, "LDZ is too small"));
    } else if lwork < lwmin {
        return Err(LapackError::invalid_argument(17, "LWORK is too small"));
    } else if liwork < liwmin {
        return Err(LapackError::invalid_argument(19, "LIWORK is too small"));
    }
    let smlnum = safmin / eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt().min(one / safmin.sqrt().sqrt());
    work[1_i32] = R::from(lwmin).expect("fits");
    iwork[1_i32] = liwmin;
    let nzcmin = if wantz && alleig {
        n
    } else if wantz && valeig {
        let (mut nz, mut i1, mut i2) = (0, 0, 0);
        (kit.larrc)('T', n, vl, vu, d, e, safmin, &mut nz, &mut i1, &mut i2);
        nz
    } else if wantz && indeig {
        iiu - iil + 1
    } else {
        0
    };
    if zquery {
        z.get_data_mut()[0] = T::from_real(R::from(nzcmin).expect("fits"));
    } else if nzc < nzcmin {
        return Err(LapackError::invalid_argument(14, "NZC is too small"));
    }
    if zquery {
        return Ok(0);
    }
    *m = 0;
    if n == 0 {
        return Ok(0);
    }
    let zi = |i: i32, j: i32| ((i - 1) + (j - 1) * ldz) as usize;
    if n == 1 {
        if alleig || indeig {
            *m = 1;
            w[1_i32] = d[1_i32];
        } else if wl < d[1_i32] && wu >= d[1_i32] {
            *m = 1;
            w[1_i32] = d[1_i32];
        }
        if wantz {
            z.get_data_mut()[zi(1, 1)] = T::from_real(one);
            isuppz[1_i32] = 1;
            isuppz[2_i32] = 1;
        }
        return Ok(0);
    }
    let mut info = 0;
    if n == 2 {
        let (mut r1, mut r2, mut cs, mut sn) = (zero, zero, zero, zero);
        if !wantz {
            let (a, b) = lae2(d[1_i32], e[1_i32], d[2_i32]);
            r1 = a;
            r2 = b;
        } else {
            let (a, b, c, s) = laev2(d[1_i32], e[1_i32], d[2_i32]);
            r1 = a;
            r2 = b;
            cs = c;
            sn = s;
        }
        let mut laeswap = false;
        if r1 < r2 {
            e[2_i32] = r1;
            r1 = r2;
            r2 = e[2_i32];
            laeswap = true;
        }
        let supp = |isuppz: &mut Fa<i32>, mm: i32| {
            if sn != zero {
                if cs != zero {
                    isuppz[2 * mm - 1] = 1;
                    isuppz[2 * mm] = 2;
                } else {
                    isuppz[2 * mm - 1] = 1;
                    isuppz[2 * mm] = 1;
                }
            } else {
                isuppz[2 * mm - 1] = 2;
                isuppz[2 * mm] = 2;
            }
        };
        if alleig || (valeig && r2 > wl && r2 <= wu) || (indeig && iil == 1) {
            *m += 1;
            let mm = *m;
            w[mm] = r2;
            if wantz {
                if laeswap {
                    z.get_data_mut()[zi(1, mm)] = T::from_real(cs);
                    z.get_data_mut()[zi(2, mm)] = T::from_real(sn);
                } else {
                    z.get_data_mut()[zi(1, mm)] = T::from_real(-sn);
                    z.get_data_mut()[zi(2, mm)] = T::from_real(cs);
                }
                supp(isuppz, mm);
            }
        }
        if alleig || (valeig && r1 > wl && r1 <= wu) || (indeig && iiu == 2) {
            *m += 1;
            let mm = *m;
            w[mm] = r1;
            if wantz {
                if laeswap {
                    z.get_data_mut()[zi(1, mm)] = T::from_real(-sn);
                    z.get_data_mut()[zi(2, mm)] = T::from_real(cs);
                } else {
                    z.get_data_mut()[zi(1, mm)] = T::from_real(cs);
                    z.get_data_mut()[zi(2, mm)] = T::from_real(sn);
                }
                supp(isuppz, mm);
            }
        }
    } else {
        let indgrs = 1;
        let inderr = 2 * n + 1;
        let indgp = 3 * n + 1;
        let indd = 4 * n + 1;
        let inde2 = 5 * n + 1;
        let indwrk = 6 * n + 1;
        let iinspl = 1;
        let iindbl = n + 1;
        let iindw = 2 * n + 1;
        let iindwk = 3 * n + 1;
        let mut scale = one;
        let mut tnrm = (kit.lanst)(Norm::Max, n, d, e);
        if tnrm > zero && tnrm < rmin {
            scale = rmin / tnrm;
        } else if tnrm > rmax {
            scale = rmax / tnrm;
        }
        if scale != one {
            for i in 1..=n {
                d[i] = scale * d[i];
            }
            for i in 1..n {
                e[i] = scale * e[i];
            }
            tnrm = tnrm * scale;
            if valeig {
                wl = wl * scale;
                wu = wu * scale;
            }
        }
        let iinfo = if *tryrac { (kit.larrr)(n, d, e) } else { -1 };
        let thresh;
        if iinfo == 0 {
            thresh = eps;
        } else {
            thresh = -eps;
            *tryrac = false;
        }
        if *tryrac {
            for i in 0..n {
                work[indd + i] = d[1 + i];
            }
        }
        for j in 1..n {
            work[inde2 + j - 1] = e[j] * e[j];
        }
        let (mut rtol1, mut rtol2);
        if !wantz {
            rtol1 = four * eps;
            rtol2 = four * eps;
        } else {
            rtol1 = kit.rtol1_z;
            rtol2 = (eps.sqrt() * R::from(5.0e-3).expect("c")).max(four * eps);
        }
        let mut pivmin = zero;
        {
            let mut e2_w = sub(work, inde2, n);
            let mut isplit_w = sub(iwork, iinspl, n);
            let mut werr_w = sub(work, inderr, n);
            let mut wgap_w = sub(work, indgp, n);
            let mut iblock_w = sub(iwork, iindbl, n);
            let mut indexw_w = sub(iwork, iindw, n);
            let mut gers_w = sub(work, indgrs, 2 * n);
            let mut wk_w = sub(work, indwrk, 6 * n);
            let mut iw_w = sub(iwork, iindwk, 5 * n);
            let iinfo = (kit.larre)(
                range,
                n,
                &mut wl,
                &mut wu,
                iil,
                iiu,
                d,
                e,
                &mut e2_w,
                rtol1,
                rtol2,
                thresh,
                &mut nsplit,
                &mut isplit_w,
                m,
                w,
                &mut werr_w,
                &mut wgap_w,
                &mut iblock_w,
                &mut indexw_w,
                &mut gers_w,
                &mut pivmin,
                &mut wk_w,
                &mut iw_w,
            )?;
            put(work, inde2, &e2_w);
            put(iwork, iinspl, &isplit_w);
            put(work, inderr, &werr_w);
            put(work, indgp, &wgap_w);
            put(iwork, iindbl, &iblock_w);
            put(iwork, iindw, &indexw_w);
            put(work, indgrs, &gers_w);
            put(work, indwrk, &wk_w);
            put(iwork, iindwk, &iw_w);
            if iinfo != 0 {
                return Ok(10 + iinfo.abs());
            }
        }
        if wantz {
            let isplit_w = sub(iwork, iinspl, n);
            let mut werr_w = sub(work, inderr, n);
            let mut wgap_w = sub(work, indgp, n);
            let iblock_w = sub(iwork, iindbl, n);
            let indexw_w = sub(iwork, iindw, n);
            let gers_w = sub(work, indgrs, 2 * n);
            let mut wk_w = sub(work, indwrk, 12 * n);
            let mut iw_w = sub(iwork, iindwk, 7 * n);
            let iinfo = (kit.larrv)(
                n,
                wl,
                wu,
                d,
                e,
                pivmin,
                &isplit_w,
                *m,
                1,
                *m,
                kit.minrgp,
                &mut rtol1,
                &mut rtol2,
                w,
                &mut werr_w,
                &mut wgap_w,
                &iblock_w,
                &indexw_w,
                &gers_w,
                z,
                ldz,
                isuppz,
                &mut wk_w,
                &mut iw_w,
            )?;
            put(work, inderr, &werr_w);
            put(work, indgp, &wgap_w);
            put(work, indwrk, &wk_w);
            put(iwork, iindwk, &iw_w);
            if iinfo != 0 {
                return Ok(20 + iinfo.abs());
            }
        } else {
            for j in 1..=*m {
                let itmp = iwork[iindbl + j - 1];
                w[j] = w[j] + e[iwork[iinspl + itmp - 1]];
            }
        }
        if *tryrac {
            let mut ibegin = 1;
            let mut wbegin = 1;
            for jblk in 1..=iwork[iindbl + *m - 1] {
                let iend = iwork[iinspl + jblk - 1];
                let inn = iend - ibegin + 1;
                let mut wend = wbegin - 1;
                while wend < *m && iwork[iindbl + wend] == jblk {
                    wend += 1;
                }
                if wend < wbegin {
                    ibegin = iend + 1;
                    continue;
                }
                let offset = iwork[iindw + wbegin - 1] - 1;
                let ifirst = iwork[iindw + wbegin - 1];
                let ilast = iwork[iindw + wend - 1];
                rtol2 = four * eps;
                let wlen = *m - wbegin + 1;
                let d_w = sub(work, indd + ibegin - 1, inn);
                let e2_w = sub(work, inde2 + ibegin - 1, inn);
                let mut w_w = sub(w, wbegin, wlen);
                let mut werr_w = sub(work, inderr + wbegin - 1, wlen);
                let mut wk_w = sub(work, indwrk, 2 * inn);
                let mut iw_w = sub(iwork, iindwk, 2 * inn);
                let _ = (kit.larrj)(
                    inn,
                    &d_w,
                    &e2_w,
                    ifirst,
                    ilast,
                    rtol2,
                    offset,
                    &mut w_w,
                    &mut werr_w,
                    &mut wk_w,
                    &mut iw_w,
                    pivmin,
                    tnrm,
                );
                put(w, wbegin, &w_w);
                put(work, inderr + wbegin - 1, &werr_w);
                put(work, indwrk, &wk_w);
                put(iwork, iindwk, &iw_w);
                ibegin = iend + 1;
                wbegin = wend + 1;
            }
        }
        if scale != one {
            let inv = one / scale;
            for i in 1..=*m {
                w[i] = inv * w[i];
            }
        }
    }
    if nsplit > 1 || n == 2 {
        if !wantz {
            (kit.lasrt)(SortOrder::Increasing, *m, w)?;
        } else {
            for j in 1..*m {
                let mut i = 0;
                let mut tmp = w[j];
                for jj in j + 1..=*m {
                    if w[jj] < tmp {
                        i = jj;
                        tmp = w[jj];
                    }
                }
                if i != 0 {
                    w[i] = w[j];
                    w[j] = tmp;
                    for r in 1..=n {
                        z.get_data_mut().swap(zi(r, i), zi(r, j));
                    }
                    let itmp = isuppz[2 * i - 1];
                    isuppz[2 * i - 1] = isuppz[2 * j - 1];
                    isuppz[2 * j - 1] = itmp;
                    let itmp = isuppz[2 * i];
                    isuppz[2 * i] = isuppz[2 * j];
                    isuppz[2 * j] = itmp;
                }
            }
        }
    }
    work[1_i32] = R::from(lwmin).expect("fits");
    iwork[1_i32] = liwmin;
    let _ = &mut info;
    Ok(info)
}
