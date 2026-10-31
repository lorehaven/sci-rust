//! Dynamic mode decomposition of snapshot pairs: `gedmd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the Dynamic Mode Decomposition (DMD) of a pair of snapshot matrices `X` and `Y` (`Y = A*X` in the least-squares sense): the SVD of `X` is truncated by a rank-selection rule, the Rayleigh quotient `S` is formed, and its eigenvalues and (optionally) the Ritz vectors, residuals and the reconstruction `B` are returned.
//!
//! # Arguments
//! `jobs`, `jobz`, `jobr`, `jobf` are the reference option characters (kept as `char`); `whtsvd` selects the SVD routine (1: `gesvd`, 2: `gesdd`, 3: `gesvdq`, 4: `gejsv`); `work`/`zwork`, `rwork` and `iwork` are workspaces whose lengths are the reference's `lwork` and friends (use the `*_work_size` functions for the minimal and optimal sizes).
//!
//! # Errors
//! The dimension arguments and the workspace lengths.
//!
//! # Returns
//! `Ok((k, info))`: the numerical rank used and the status code.
//!
//! The `*_work_size` functions return the reference's workspace-query results: `(iwork(1), work(1), work(2))` for the real routines (minimal `liwork`, minimal and optimal `lwork`) and `(iwork(1), rwork(1), zwork(1), zwork(2))` for the complex ones. For `whtsvd = 4` in the complex routines the optimal `lzwork` is the minimal `gejsv` workspace (the crate's `gejsv` has no optimal-size query).

#![allow(
    redundant_semicolons,
    non_snake_case,
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    unused_imports,
    dead_code,
    clippy::wildcard_imports,
    unreachable_code,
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
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::axpy::{caxpy, daxpy, saxpy, zaxpy};
use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::blas::lsame::lsame;
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::geev::{
    cgeev, cgeev_work_size, dgeev, dgeev_work_size, sgeev, sgeev_work_size, zgeev, zgeev_work_size,
};
use crate::gejsv::{cgejsv, cgejsv_work_size, dgejsv, sgejsv, zgejsv, zgejsv_work_size};
use crate::gesdd::{
    cgesdd, cgesdd_work_size, dgesdd, dgesdd_work_size, sgesdd, sgesdd_work_size, zgesdd,
    zgesdd_work_size,
};
use crate::gesvd::{
    cgesvd, cgesvd_work_size, dgesvd, dgesvd_work_size, sgesvd, sgesvd_work_size, zgesvd,
    zgesvd_work_size,
};
use crate::gesvdq::{
    cgesvdq, cgesvdq_work_size, dgesvdq, dgesvdq_work_size, sgesvdq, sgesvdq_work_size, zgesvdq,
    zgesvdq_work_size,
};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::isnan::{disnan, sisnan};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{dlange, slange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::*;
use crate::roundup_lwork::{droundup_lwork, sroundup_lwork};

type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
#[allow(dead_code)]
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
#[allow(dead_code)]
fn fmin<X: PartialOrd>(a: X, b: X) -> X {
    if b < a { b } else { a }
}

#[allow(dead_code)]
const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

#[allow(dead_code)]
const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

#[allow(dead_code)]
fn fsign<R: RealScalar>(a: R, b: R) -> R {
    a.abs().copysign(b)
}

/// Fortran `EXPONENT(x)`: `e` with `x = f * 2^e`, `0.5 <= |f| < 1` (0 for zero).
#[allow(dead_code)]
fn fexponent<R: RealScalar>(x: R) -> i32 {
    if x == R::zero() || !x.is_finite() {
        return 0;
    }
    let (m, e, _) = num_core::Float::integer_decode(x);
    i32::from(e) + (64 - m.leading_zeros() as i32)
}

/// Fortran `INT(x)` of a real.
#[allow(dead_code)]
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `sgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn sgedmd_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    ldz: i32,
    ldb: i32,
    ldw: i32,
    lds: i32,
) -> Result<(i32, f32, f32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut reig_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let reig = &mut reig_s;
    let mut imeig_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let imeig = &mut imeig_s;
    let mut z_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut w_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let w = &mut w_s;
    let mut s_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f32 = zero;
    let mut rootsc: f32 = zero;
    let mut scale: f32 = zero;
    let mut small: f32 = zero;
    let mut ssum: f32 = zero;
    let mut xscl1: f32 = zero;
    let mut xscl2: f32 = zero;
    let mut tbig: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut ab_s: Fa<f32> = FortranArray::new(
        &vec![zero; ((2) * (2)) as usize],
        &[(2) as usize, (2) as usize],
    );
    let ab = &mut ab_s;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    let mut rdummy2_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy2 = &mut rdummy2_s;
    lwork = -1;
    liwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(18);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(21);
    } else if (ldw < n) {
        info = -(23);
    } else if (lds < n) {
        info = -(25);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
            }
        }
        mlwork = imax(2, n);
        olwork = imax(2, n);
        iminwr = 1;
        if (whtsvd == 1) {
            mwrsvd = imax(imax(1, ((3 * imin(m, n)) + imax(m, n))), (5 * imin(m, n)));
            mlwork = imax(mlwork, (n + mwrsvd));
            if lquery {
                {
                    let q_ = sgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = imax(mwrsvd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsvd));
            }
        } else if (whtsvd == 2) {
            mwrsdd = (((3 * imin(m, n)) * imin(m, n))
                + imax(
                    imax(m, n),
                    (((5 * imin(m, n)) * imin(m, n)) + (4 * imin(m, n))),
                ));
            mlwork = imax(mlwork, (n + mwrsdd));
            iminwr = (8 * imin(m, n));
            if lquery {
                {
                    let q_ = sgesdd_work_size(SvdJob::Overwrite, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsdd));
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    sgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                rdummy[1_i32] = w1_;
                rdummy[2_i32] = w2_;
                rdummy2[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi(rdummy[2_i32]);
            mlwork = imax(mlwork, ((n + mwrsvq) + toi(rdummy2[1_i32])));
            if lquery {
                lwrsvq = toi(rdummy[1_i32]);
                olwork = imax(olwork, ((n + lwrsvq) + toi(rdummy2[1_i32])));
            }
        } else if (whtsvd == 4) {
            mwrsvj = imax(
                imax(imax(7, ((2 * m) + n)), ((4 * n) + (n * n))),
                (((2 * n) + (n * n)) + 6),
            );
            mlwork = imax(mlwork, (n + mwrsvj));
            iminwr = imax(3, (m + (3 * n)));
            if lquery {
                olwork = imax(olwork, (n + mwrsvj));
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        if wntzl {
            mwrkev = imax(1, (4 * n));
        } else {
            mwrkev = imax(1, (3 * n));
        }
        mlwork = imax(mlwork, (n + mwrkev));
        if lquery {
            if wntzl {
                {
                    let q_ = sgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = sgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = imax(mwrkev, toi(rdummy[1_i32]));
            olwork = imax(olwork, (n + lwrkev));
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(29);
        }
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(27);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    ofl = slamch(MachineParam::OverflowThreshold);
    small = slamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    slassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        sscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        slascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = isamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            sscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    slassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        sscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        slascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = isamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let r_ = sgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (iwork.len() as i32 - 0).max(1);
            let mut w4_ = vwin(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = sgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            vput_(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((lwork - n) - imax(2, m)).max(1);
            let mut w10_ = vwin(work, (((n + imax(2, m)) + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (imax(2, m)).max(1);
            let mut w12_ = vwin(work, ((n + 1) - 1), w12_n);
            let w12_o = w12_.clone();
            let t_ = sgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, work, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, &mut w10_, &mut w12_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(work, (((n + imax(2, m)) + 1) - 1), w10_n, &w10_, &w10_o);
            vput_(work, ((n + 1) - 1), w12_n, &w12_, &w12_o);
        }
        {
            slacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(work, 0, sva_n);
            let sva_o = sva_.clone();
            let wk__off = ((n + 1) - 1);
            let wk__n = work.len() as i32 - wk__off;
            let mut wk_ = vwin(work, wk__off, wk__n);
            let wk__o = wk_.clone();
            let r_ = sgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Keep,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                &mut wk_,
                iwork,
            )?;
            info1 = r_;
            vput_(work, 0, sva_n, &sva_, &sva_o);
            vput_(work, wk__off, wk__n, &wk_, &wk__o);
        }
        {
            slacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = work[(n + 1)];
        xscl2 = work[(n + 2)];
        if (xscl1 != xscl2) {
            {
                slascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    if (work[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[i] <= (work[1_i32] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[(i + 1)] <= (work[i] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    sscal(n, (one / work[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[(n + i)] = (one / work[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = ((work[(n + i)]) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            sgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                one,
                y,
                ldy,
                w,
                ldw,
                zero,
                z,
                ldz,
            )?;
        }
        {
            slacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                k,
                m,
                one,
                x,
                ldx,
                z,
                ldz,
                zero,
                s,
                lds,
            )?;
        }
    } else {
        {
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                n,
                m,
                one,
                x,
                ldx,
                y,
                ldy,
                zero,
                z,
                ldz,
            )?;
        }
        {
            sgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                one,
                z,
                ldz,
                w,
                ldw,
                zero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    slacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    slacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = sgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = sgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    sgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    sgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        s,
                        lds,
                    )?;
                }
                {
                    sgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        one,
                        y,
                        ldy,
                        s,
                        lds,
                        zero,
                        z,
                        ldz,
                    )?;
                }
                {
                    slacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        slacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                sgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    one,
                    z,
                    ldz,
                    w,
                    ldw,
                    zero,
                    s,
                    lds,
                )?;
            }
            {
                sgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    one,
                    y,
                    ldy,
                    s,
                    lds,
                    zero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                sgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    one,
                    x,
                    ldx,
                    w,
                    ldw,
                    zero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            i = 1;
            while (i <= k) {
                if (imeig[i] == zero) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        saxpy(m, -(reig[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = snrm2(m, &w2_, 1);
                        r_
                    };
                    i = (i + 1);
                } else {
                    ab[(1_i32, 1_i32)] = reig[i];
                    ab[(2_i32, 1_i32)] = -(imeig[i]);
                    ab[(1_i32, 2_i32)] = imeig[i];
                    ab[(2_i32, 2_i32)] = reig[i];
                    {
                        let w2_ld = (ldz).max(1);
                        let w2_ = mwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((m), (2))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                        );
                        let w4_o = w4_.clone();
                        sgemm(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            m,
                            2,
                            2,
                            -(one),
                            &w2_,
                            ldz,
                            ab,
                            2,
                            one,
                            &mut w4_,
                            ldy,
                        )?;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ld = (ldy).max(1);
                        let w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (2)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - ((n + 1) - 1)).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                        );
                        let w4_o = w4_.clone();
                        let r_ = slange(Norm::Frobenius, m, 2, &w2_, ldy, &mut w4_);
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                            &w4_,
                            &w4_o,
                        );
                        r_
                    };
                    res[(i + 1)] = res[i];
                    i = (i + 2);
                }
            }
        }
    }
    if (whtsvd == 4) {
        work[(n + 1)] = xscl1;
        work[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
    }

    Ok((iwork[1_i32], work[1_i32], work[2_i32]))
}

/// Real Single Precision implementation of `sgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn sgedmd(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut y: &mut Fa<f32>,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    mut reig: &mut Fa<f32>,
    mut imeig: &mut Fa<f32>,
    mut z: &mut Fa<f32>,
    ldz: i32,
    mut res: &mut Fa<f32>,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut w: &mut Fa<f32>,
    ldw: i32,
    mut s: &mut Fa<f32>,
    lds: i32,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f32 = zero;
    let mut rootsc: f32 = zero;
    let mut scale: f32 = zero;
    let mut small: f32 = zero;
    let mut ssum: f32 = zero;
    let mut xscl1: f32 = zero;
    let mut xscl2: f32 = zero;
    let mut tbig: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut ab_s: Fa<f32> = FortranArray::new(
        &vec![zero; ((2) * (2)) as usize],
        &[(2) as usize, (2) as usize],
    );
    let ab = &mut ab_s;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    let mut rdummy2_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy2 = &mut rdummy2_s;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(18);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(21);
    } else if (ldw < n) {
        info = -(23);
    } else if (lds < n) {
        info = -(25);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        mlwork = imax(2, n);
        olwork = imax(2, n);
        iminwr = 1;
        if (whtsvd == 1) {
            mwrsvd = imax(imax(1, ((3 * imin(m, n)) + imax(m, n))), (5 * imin(m, n)));
            mlwork = imax(mlwork, (n + mwrsvd));
            if lquery {
                {
                    let q_ = sgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = imax(mwrsvd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsvd));
            }
        } else if (whtsvd == 2) {
            mwrsdd = (((3 * imin(m, n)) * imin(m, n))
                + imax(
                    imax(m, n),
                    (((5 * imin(m, n)) * imin(m, n)) + (4 * imin(m, n))),
                ));
            mlwork = imax(mlwork, (n + mwrsdd));
            iminwr = (8 * imin(m, n));
            if lquery {
                {
                    let q_ = sgesdd_work_size(SvdJob::Overwrite, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsdd));
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    sgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                rdummy[1_i32] = w1_;
                rdummy[2_i32] = w2_;
                rdummy2[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi(rdummy[2_i32]);
            mlwork = imax(mlwork, ((n + mwrsvq) + toi(rdummy2[1_i32])));
            if lquery {
                lwrsvq = toi(rdummy[1_i32]);
                olwork = imax(olwork, ((n + lwrsvq) + toi(rdummy2[1_i32])));
            }
        } else if (whtsvd == 4) {
            mwrsvj = imax(
                imax(imax(7, ((2 * m) + n)), ((4 * n) + (n * n))),
                (((2 * n) + (n * n)) + 6),
            );
            mlwork = imax(mlwork, (n + mwrsvj));
            iminwr = imax(3, (m + (3 * n)));
            if lquery {
                olwork = imax(olwork, (n + mwrsvj));
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        if wntzl {
            mwrkev = imax(1, (4 * n));
        } else {
            mwrkev = imax(1, (3 * n));
        }
        mlwork = imax(mlwork, (n + mwrkev));
        if lquery {
            if wntzl {
                {
                    let q_ = sgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = sgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = imax(mwrkev, toi(rdummy[1_i32]));
            olwork = imax(olwork, (n + lwrkev));
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(29);
        }
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(27);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((k, info));
        }
    }
    ofl = slamch(MachineParam::OverflowThreshold);
    small = slamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    slassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((k, info));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        sscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        slascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = isamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            sscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    slassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            slascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        sscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        slascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = isamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let r_ = sgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (iwork.len() as i32 - 0).max(1);
            let mut w4_ = vwin(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = sgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            vput_(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((lwork - n) - imax(2, m)).max(1);
            let mut w10_ = vwin(work, (((n + imax(2, m)) + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (imax(2, m)).max(1);
            let mut w12_ = vwin(work, ((n + 1) - 1), w12_n);
            let w12_o = w12_.clone();
            let t_ = sgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, work, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, &mut w10_, &mut w12_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(work, (((n + imax(2, m)) + 1) - 1), w10_n, &w10_, &w10_o);
            vput_(work, ((n + 1) - 1), w12_n, &w12_, &w12_o);
        }
        {
            slacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(work, 0, sva_n);
            let sva_o = sva_.clone();
            let wk__off = ((n + 1) - 1);
            let wk__n = work.len() as i32 - wk__off;
            let mut wk_ = vwin(work, wk__off, wk__n);
            let wk__o = wk_.clone();
            let r_ = sgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Keep,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                &mut wk_,
                iwork,
            )?;
            info1 = r_;
            vput_(work, 0, sva_n, &sva_, &sva_o);
            vput_(work, wk__off, wk__n, &wk_, &wk__o);
        }
        {
            slacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = work[(n + 1)];
        xscl2 = work[(n + 2)];
        if (xscl1 != xscl2) {
            {
                slascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((k, info));
        }
    }
    if (work[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[i] <= (work[1_i32] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[(i + 1)] <= (work[i] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    sscal(n, (one / work[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[(n + i)] = (one / work[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = ((work[(n + i)]) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            sgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                one,
                y,
                ldy,
                w,
                ldw,
                zero,
                z,
                ldz,
            )?;
        }
        {
            slacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                k,
                m,
                one,
                x,
                ldx,
                z,
                ldz,
                zero,
                s,
                lds,
            )?;
        }
    } else {
        {
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                n,
                m,
                one,
                x,
                ldx,
                y,
                ldy,
                zero,
                z,
                ldz,
            )?;
        }
        {
            sgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                one,
                z,
                ldz,
                w,
                ldw,
                zero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    slacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    slacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = sgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = sgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((k, info));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    sgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    sgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        s,
                        lds,
                    )?;
                }
                {
                    sgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        one,
                        y,
                        ldy,
                        s,
                        lds,
                        zero,
                        z,
                        ldz,
                    )?;
                }
                {
                    slacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        slacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                sgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    one,
                    z,
                    ldz,
                    w,
                    ldw,
                    zero,
                    s,
                    lds,
                )?;
            }
            {
                sgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    one,
                    y,
                    ldy,
                    s,
                    lds,
                    zero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                sgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    one,
                    x,
                    ldx,
                    w,
                    ldw,
                    zero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            i = 1;
            while (i <= k) {
                if (imeig[i] == zero) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        saxpy(m, -(reig[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = snrm2(m, &w2_, 1);
                        r_
                    };
                    i = (i + 1);
                } else {
                    ab[(1_i32, 1_i32)] = reig[i];
                    ab[(2_i32, 1_i32)] = -(imeig[i]);
                    ab[(1_i32, 2_i32)] = imeig[i];
                    ab[(2_i32, 2_i32)] = reig[i];
                    {
                        let w2_ld = (ldz).max(1);
                        let w2_ = mwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((m), (2))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                        );
                        let w4_o = w4_.clone();
                        sgemm(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            m,
                            2,
                            2,
                            -(one),
                            &w2_,
                            ldz,
                            ab,
                            2,
                            one,
                            &mut w4_,
                            ldy,
                        )?;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ld = (ldy).max(1);
                        let w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (2)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - ((n + 1) - 1)).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                        );
                        let w4_o = w4_.clone();
                        let r_ = slange(Norm::Frobenius, m, 2, &w2_, ldy, &mut w4_);
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                            &w4_,
                            &w4_o,
                        );
                        r_
                    };
                    res[(i + 1)] = res[i];
                    i = (i + 2);
                }
            }
        }
    }
    if (whtsvd == 4) {
        work[(n + 1)] = xscl1;
        work[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}

/// Real Double Precision implementation of `dgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn dgedmd_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    ldz: i32,
    ldb: i32,
    ldw: i32,
    lds: i32,
) -> Result<(i32, f64, f64)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut reig_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let reig = &mut reig_s;
    let mut imeig_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let imeig = &mut imeig_s;
    let mut z_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut w_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let w = &mut w_s;
    let mut s_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f64 = zero;
    let mut rootsc: f64 = zero;
    let mut scale: f64 = zero;
    let mut small: f64 = zero;
    let mut ssum: f64 = zero;
    let mut xscl1: f64 = zero;
    let mut xscl2: f64 = zero;
    let mut tbig: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut ab_s: Fa<f64> = FortranArray::new(
        &vec![zero; ((2) * (2)) as usize],
        &[(2) as usize, (2) as usize],
    );
    let ab = &mut ab_s;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    let mut rdummy2_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy2 = &mut rdummy2_s;
    lwork = -1;
    liwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(18);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(21);
    } else if (ldw < n) {
        info = -(23);
    } else if (lds < n) {
        info = -(25);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
            }
        }
        mlwork = imax(2, n);
        olwork = imax(2, n);
        iminwr = 1;
        if (whtsvd == 1) {
            mwrsvd = imax(imax(1, ((3 * imin(m, n)) + imax(m, n))), (5 * imin(m, n)));
            mlwork = imax(mlwork, (n + mwrsvd));
            if lquery {
                {
                    let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = imax(mwrsvd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsvd));
            }
        } else if (whtsvd == 2) {
            mwrsdd = (((3 * imin(m, n)) * imin(m, n))
                + imax(
                    imax(m, n),
                    (((5 * imin(m, n)) * imin(m, n)) + (4 * imin(m, n))),
                ));
            mlwork = imax(mlwork, (n + mwrsdd));
            iminwr = (8 * imin(m, n));
            if lquery {
                {
                    let q_ = dgesdd_work_size(SvdJob::Overwrite, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsdd));
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    dgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                rdummy[1_i32] = w1_;
                rdummy[2_i32] = w2_;
                rdummy2[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi(rdummy[2_i32]);
            mlwork = imax(mlwork, ((n + mwrsvq) + toi(rdummy2[1_i32])));
            if lquery {
                lwrsvq = imax(mwrsvq, toi(rdummy[1_i32]));
                olwork = imax(olwork, ((n + lwrsvq) + toi(rdummy2[1_i32])));
            }
        } else if (whtsvd == 4) {
            mwrsvj = imax(
                imax(imax(7, ((2 * m) + n)), ((4 * n) + (n * n))),
                (((2 * n) + (n * n)) + 6),
            );
            mlwork = imax(mlwork, (n + mwrsvj));
            iminwr = imax(3, (m + (3 * n)));
            if lquery {
                olwork = imax(olwork, (n + mwrsvj));
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        if wntzl {
            mwrkev = imax(1, (4 * n));
        } else {
            mwrkev = imax(1, (3 * n));
        }
        mlwork = imax(mlwork, (n + mwrkev));
        if lquery {
            if wntzl {
                {
                    let q_ = dgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = dgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = imax(mwrkev, toi(rdummy[1_i32]));
            olwork = imax(olwork, (n + lwrkev));
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(29);
        }
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(27);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    ofl = dlamch(MachineParam::OverflowThreshold);
    small = dlamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    dlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        dscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        dlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = idamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            dscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    dlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        dscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        dlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = idamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let r_ = dgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (iwork.len() as i32 - 0).max(1);
            let mut w4_ = vwin(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = dgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            vput_(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((lwork - n) - imax(2, m)).max(1);
            let mut w10_ = vwin(work, (((n + imax(2, m)) + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (imax(2, m)).max(1);
            let mut w12_ = vwin(work, ((n + 1) - 1), w12_n);
            let w12_o = w12_.clone();
            let t_ = dgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, work, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, &mut w10_, &mut w12_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(work, (((n + imax(2, m)) + 1) - 1), w10_n, &w10_, &w10_o);
            vput_(work, ((n + 1) - 1), w12_n, &w12_, &w12_o);
        }
        {
            dlacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(work, 0, sva_n);
            let sva_o = sva_.clone();
            let wk__off = ((n + 1) - 1);
            let wk__n = work.len() as i32 - wk__off;
            let mut wk_ = vwin(work, wk__off, wk__n);
            let wk__o = wk_.clone();
            let r_ = dgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Keep,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                &mut wk_,
                iwork,
            )?;
            info1 = r_;
            vput_(work, 0, sva_n, &sva_, &sva_o);
            vput_(work, wk__off, wk__n, &wk_, &wk__o);
        }
        {
            dlacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = work[(n + 1)];
        xscl2 = work[(n + 2)];
        if (xscl1 != xscl2) {
            {
                dlascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    if (work[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[i] <= (work[1_i32] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[(i + 1)] <= (work[i] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    dscal(n, (one / work[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[(n + i)] = (one / work[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = ((work[(n + i)]) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            dgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                one,
                y,
                ldy,
                w,
                ldw,
                zero,
                z,
                ldz,
            )?;
        }
        {
            dlacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                k,
                m,
                one,
                x,
                ldx,
                z,
                ldz,
                zero,
                s,
                lds,
            )?;
        }
    } else {
        {
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                n,
                m,
                one,
                x,
                ldx,
                y,
                ldy,
                zero,
                z,
                ldz,
            )?;
        }
        {
            dgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                one,
                z,
                ldz,
                w,
                ldw,
                zero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    dlacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    dlacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = dgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = dgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    dgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    dgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        s,
                        lds,
                    )?;
                }
                {
                    dgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        one,
                        y,
                        ldy,
                        s,
                        lds,
                        zero,
                        z,
                        ldz,
                    )?;
                }
                {
                    dlacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        dlacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                dgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    one,
                    z,
                    ldz,
                    w,
                    ldw,
                    zero,
                    s,
                    lds,
                )?;
            }
            {
                dgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    one,
                    y,
                    ldy,
                    s,
                    lds,
                    zero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                dgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    one,
                    x,
                    ldx,
                    w,
                    ldw,
                    zero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            i = 1;
            while (i <= k) {
                if (imeig[i] == zero) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        daxpy(m, -(reig[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = dnrm2(m, &w2_, 1);
                        r_
                    };
                    i = (i + 1);
                } else {
                    ab[(1_i32, 1_i32)] = reig[i];
                    ab[(2_i32, 1_i32)] = -(imeig[i]);
                    ab[(1_i32, 2_i32)] = imeig[i];
                    ab[(2_i32, 2_i32)] = reig[i];
                    {
                        let w2_ld = (ldz).max(1);
                        let w2_ = mwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((m), (2))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                        );
                        let w4_o = w4_.clone();
                        dgemm(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            m,
                            2,
                            2,
                            -(one),
                            &w2_,
                            ldz,
                            ab,
                            2,
                            one,
                            &mut w4_,
                            ldy,
                        )?;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ld = (ldy).max(1);
                        let w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (2)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - ((n + 1) - 1)).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                        );
                        let w4_o = w4_.clone();
                        let r_ = dlange(Norm::Frobenius, m, 2, &w2_, ldy, &mut w4_);
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                            &w4_,
                            &w4_o,
                        );
                        r_
                    };
                    res[(i + 1)] = res[i];
                    i = (i + 2);
                }
            }
        }
    }
    if (whtsvd == 4) {
        work[(n + 1)] = xscl1;
        work[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
    }

    Ok((iwork[1_i32], work[1_i32], work[2_i32]))
}

/// Real Double Precision implementation of `dgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn dgedmd(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut y: &mut Fa<f64>,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    mut reig: &mut Fa<f64>,
    mut imeig: &mut Fa<f64>,
    mut z: &mut Fa<f64>,
    ldz: i32,
    mut res: &mut Fa<f64>,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut w: &mut Fa<f64>,
    ldw: i32,
    mut s: &mut Fa<f64>,
    lds: i32,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f64 = zero;
    let mut rootsc: f64 = zero;
    let mut scale: f64 = zero;
    let mut small: f64 = zero;
    let mut ssum: f64 = zero;
    let mut xscl1: f64 = zero;
    let mut xscl2: f64 = zero;
    let mut tbig: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut ab_s: Fa<f64> = FortranArray::new(
        &vec![zero; ((2) * (2)) as usize],
        &[(2) as usize, (2) as usize],
    );
    let ab = &mut ab_s;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    let mut rdummy2_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy2 = &mut rdummy2_s;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(18);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(21);
    } else if (ldw < n) {
        info = -(23);
    } else if (lds < n) {
        info = -(25);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        mlwork = imax(2, n);
        olwork = imax(2, n);
        iminwr = 1;
        if (whtsvd == 1) {
            mwrsvd = imax(imax(1, ((3 * imin(m, n)) + imax(m, n))), (5 * imin(m, n)));
            mlwork = imax(mlwork, (n + mwrsvd));
            if lquery {
                {
                    let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = imax(mwrsvd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsvd));
            }
        } else if (whtsvd == 2) {
            mwrsdd = (((3 * imin(m, n)) * imin(m, n))
                + imax(
                    imax(m, n),
                    (((5 * imin(m, n)) * imin(m, n)) + (4 * imin(m, n))),
                ));
            mlwork = imax(mlwork, (n + mwrsdd));
            iminwr = (8 * imin(m, n));
            if lquery {
                {
                    let q_ = dgesdd_work_size(SvdJob::Overwrite, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi(rdummy[1_i32]));
                olwork = imax(olwork, (n + lwrsdd));
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    dgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                rdummy[1_i32] = w1_;
                rdummy[2_i32] = w2_;
                rdummy2[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi(rdummy[2_i32]);
            mlwork = imax(mlwork, ((n + mwrsvq) + toi(rdummy2[1_i32])));
            if lquery {
                lwrsvq = imax(mwrsvq, toi(rdummy[1_i32]));
                olwork = imax(olwork, ((n + lwrsvq) + toi(rdummy2[1_i32])));
            }
        } else if (whtsvd == 4) {
            mwrsvj = imax(
                imax(imax(7, ((2 * m) + n)), ((4 * n) + (n * n))),
                (((2 * n) + (n * n)) + 6),
            );
            mlwork = imax(mlwork, (n + mwrsvj));
            iminwr = imax(3, (m + (3 * n)));
            if lquery {
                olwork = imax(olwork, (n + mwrsvj));
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        if wntzl {
            mwrkev = imax(1, (4 * n));
        } else {
            mwrkev = imax(1, (3 * n));
        }
        mlwork = imax(mlwork, (n + mwrkev));
        if lquery {
            if wntzl {
                {
                    let q_ = dgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = dgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = imax(mwrkev, toi(rdummy[1_i32]));
            olwork = imax(olwork, (n + lwrkev));
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(29);
        }
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(27);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((k, info));
        }
    }
    ofl = dlamch(MachineParam::OverflowThreshold);
    small = dlamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    dlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((k, info));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        dscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        dlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = idamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            dscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    dlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                m,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        work[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (m).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (m).max(1)
                                    - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            dlascl(MatrixType::General, 0, 0, work[i], one, m, 1, &mut w2_, m)?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    work[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        dscal(m, (one / work[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (work[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (m).max(1)
                                - 1)
                                / (m).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        dlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(work[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            m,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = idamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )] != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let r_ = dgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lwork - n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (iwork.len() as i32 - 0).max(1);
            let mut w4_ = vwin(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = dgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                work,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            vput_(
                iwork,
                0,
                i32::min(w4_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((lwork - n) - imax(2, m)).max(1);
            let mut w10_ = vwin(work, (((n + imax(2, m)) + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (imax(2, m)).max(1);
            let mut w12_ = vwin(work, ((n + 1) - 1), w12_n);
            let w12_o = w12_.clone();
            let t_ = dgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, work, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, &mut w10_, &mut w12_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(work, (((n + imax(2, m)) + 1) - 1), w10_n, &w10_, &w10_o);
            vput_(work, ((n + 1) - 1), w12_n, &w12_, &w12_o);
        }
        {
            dlacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::Transpose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(work, 0, sva_n);
            let sva_o = sva_.clone();
            let wk__off = ((n + 1) - 1);
            let wk__n = work.len() as i32 - wk__off;
            let mut wk_ = vwin(work, wk__off, wk__n);
            let wk__o = wk_.clone();
            let r_ = dgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Keep,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                &mut wk_,
                iwork,
            )?;
            info1 = r_;
            vput_(work, 0, sva_n, &sva_, &sva_o);
            vput_(work, wk__off, wk__n, &wk_, &wk__o);
        }
        {
            dlacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = work[(n + 1)];
        xscl2 = work[(n + 2)];
        if (xscl1 != xscl2) {
            {
                dlascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((k, info));
        }
    }
    if (work[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[i] <= (work[1_i32] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((work[(i + 1)] <= (work[i] * tol)) || (work[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (work[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    dscal(n, (one / work[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[(n + i)] = (one / work[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = ((work[(n + i)]) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            dgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                one,
                y,
                ldy,
                w,
                ldw,
                zero,
                z,
                ldz,
            )?;
        }
        {
            dlacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                k,
                m,
                one,
                x,
                ldx,
                z,
                ldz,
                zero,
                s,
                lds,
            )?;
        }
    } else {
        {
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                k,
                n,
                m,
                one,
                x,
                ldx,
                y,
                ldy,
                zero,
                z,
                ldz,
            )?;
        }
        {
            dgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                one,
                z,
                ldz,
                w,
                ldw,
                zero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    dlacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    dlacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = dgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lwork - n).max(1);
            let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let r_ = dgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                reig,
                imeig,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((k, info));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    dgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    dgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        one,
                        z,
                        ldz,
                        w,
                        ldw,
                        zero,
                        s,
                        lds,
                    )?;
                }
                {
                    dgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        one,
                        y,
                        ldy,
                        s,
                        lds,
                        zero,
                        z,
                        ldz,
                    )?;
                }
                {
                    dlacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        dlacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                dgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    one,
                    z,
                    ldz,
                    w,
                    ldw,
                    zero,
                    s,
                    lds,
                )?;
            }
            {
                dgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    one,
                    y,
                    ldy,
                    s,
                    lds,
                    zero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                dgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    one,
                    x,
                    ldx,
                    w,
                    ldw,
                    zero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            i = 1;
            while (i <= k) {
                if (imeig[i] == zero) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        daxpy(m, -(reig[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = dnrm2(m, &w2_, 1);
                        r_
                    };
                    i = (i + 1);
                } else {
                    ab[(1_i32, 1_i32)] = reig[i];
                    ab[(2_i32, 1_i32)] = -(imeig[i]);
                    ab[(1_i32, 2_i32)] = imeig[i];
                    ab[(2_i32, 2_i32)] = reig[i];
                    {
                        let w2_ld = (ldz).max(1);
                        let w2_ = mwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((m), (2))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                        );
                        let w4_o = w4_.clone();
                        dgemm(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            m,
                            2,
                            2,
                            -(one),
                            &w2_,
                            ldz,
                            ab,
                            2,
                            one,
                            &mut w4_,
                            ldy,
                        )?;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (2))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ld = (ldy).max(1);
                        let w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (2)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - ((n + 1) - 1)).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                        );
                        let w4_o = w4_.clone();
                        let r_ = dlange(Norm::Frobenius, m, 2, &w2_, ldy, &mut w4_);
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::max((m), (2)))),
                            &w4_,
                            &w4_o,
                        );
                        r_
                    };
                    res[(i + 1)] = res[i];
                    i = (i + 2);
                }
            }
        }
    }
    if (whtsvd == 4) {
        work[(n + 1)] = xscl1;
        work[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}

/// Complex Single Precision implementation of `cgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cgedmd_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    ldz: i32,
    ldb: i32,
    ldw: i32,
    lds: i32,
) -> Result<(i32, f32, Complex<f32>, Complex<f32>)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut eigs_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 2], &[2]);
    let eigs = &mut eigs_s;
    let mut z_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut w_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let w = &mut w_s;
    let mut s_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut zwork_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 2], &[2]);
    let zwork = &mut zwork_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut liwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lzwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f32 = zero;
    let mut rootsc: f32 = zero;
    let mut scale: f32 = zero;
    let mut small: f32 = zero;
    let mut ssum: f32 = zero;
    let mut xscl1: f32 = zero;
    let mut xscl2: f32 = zero;
    let mut tbig: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvj: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lzwork = -1;
    liwork = -1;
    lrwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = (((lzwork == -(1)) || (liwork == -(1))) || (lrwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(17);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(20);
    } else if (ldw < n) {
        info = -(22);
    } else if (lds < n) {
        info = -(24);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                rwork[1_i32] = fr(1);
                zwork[1_i32] = T::from_real(fr(2));
                zwork[2_i32] = T::from_real(fr(2));
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
            }
        }
        iminwr = 1;
        mlrwrk = imax(1, n);
        mlwork = 2;
        olwork = 2;
        if (whtsvd == 1) {
            mwrsvd = imax(1, ((2 * imin(m, n)) + imax(m, n)));
            mlwork = imax(mlwork, mwrsvd);
            mlrwrk = imax(mlrwrk, (n + (5 * imin(m, n))));
            if lquery {
                {
                    let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvd);
            }
        } else if (whtsvd == 2) {
            mwrsdd = ((((2 * imin(m, n)) * imin(m, n)) + (2 * imin(m, n))) + imax(m, n));
            mlwork = imax(mlwork, mwrsdd);
            iminwr = (8 * imin(m, n));
            mlrwrk = imax(
                mlrwrk,
                (n + imax(
                    imax(
                        (((5 * imin(m, n)) * imin(m, n)) + (7 * imin(m, n))),
                        (((5 * imin(m, n)) * imin(m, n)) + (5 * imin(m, n))),
                    ),
                    ((((2 * imax(m, n)) * imin(m, n)) + ((2 * imin(m, n)) * imin(m, n)))
                        + imin(m, n)),
                )),
            );
            if lquery {
                {
                    let q_ = cgesdd_work_size(SvdJob::Overwrite, m, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi((zwork[1_i32]).real_part()));
                olwork = imax(olwork, lwrsdd);
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    cgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                zwork[1_i32] = w1_;
                zwork[2_i32] = w2_;
                rdummy[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvq);
            mlrwrk = imax(mlrwrk, (n + toi(rdummy[1_i32])));
            if lquery {
                lwrsvq = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvq);
            }
        } else if (whtsvd == 4) {
            {
                let (mw_, mr_, mi_) = cgejsv_work_size(
                    JsvAccuracy::RowPivot,
                    JsvLeft::Thin,
                    JsvRight::Jacobi,
                    false,
                    m,
                    n,
                );
                iwork[1_i32] = mi_ as i32;
                zwork[1_i32] = T::from_real(fr(mw_ as i32));
                zwork[2_i32] = T::from_real(fr(mw_ as i32));
                rdummy[1_i32] = fr(mr_ as i32);
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvj = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvj);
            mlrwrk = imax(mlrwrk, (n + imax(7, toi(rdummy[1_i32]))));
            if lquery {
                lwrsvj = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvj);
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        mwrkev = imax(1, (2 * n));
        mlwork = imax(mlwork, mwrkev);
        mlrwrk = imax(mlrwrk, (n + (2 * n)));
        if lquery {
            if wntzl {
                {
                    let q_ = cgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = cgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, lwrkev);
            olwork = imax(2, olwork);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(30);
        }
        if ((lrwork < mlrwrk) && (!(lquery))) {
            info = -(28);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(26);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        rwork[1_i32] = fr(mlrwrk);
        zwork[1_i32] = T::new(fr(mlwork), zero);
        zwork[2_i32] = T::new(fr(olwork), zero);
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    ofl = (slamch(MachineParam::OverflowThreshold) * slamch(MachineParam::Precision));
    small = slamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    classq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        csscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        clascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldy,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = icamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    classq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        csscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldx).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx).max(1)
                                - 1)
                                / (ldx).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        clascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldx,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = icamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = cgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(rwork, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (iwork.len() as i32 - 0).max(1);
            let mut w6_ = vwin(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w6_o = w6_.clone();
            let r_ = cgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
            vput_(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w6_,
                &w6_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = (lrwork - n).max(1);
            let mut w10_ = vwin(rwork, ((n + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let t_ = cgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, rwork, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, zwork, &mut w10_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(rwork, ((n + 1) - 1), w10_n, &w10_, &w10_o);
        }
        {
            clacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(rwork, 0, sva_n);
            let sva_o = sva_.clone();
            let rw__off = ((n + 1) - 1);
            let rw__n = rwork.len() as i32 - rw__off;
            let mut rw_ = vwin(rwork, rw__off, rw__n);
            let rw__o = rw_.clone();
            let r_ = cgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Keep,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                zwork,
                &mut rw_,
                iwork,
            )?;
            info1 = r_;
            vput_(rwork, 0, sva_n, &sva_, &sva_o);
            vput_(rwork, rw__off, rw__n, &rw_, &rw__o);
        }
        {
            clacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = rwork[(n + 1)];
        xscl2 = rwork[(n + 2)];
        if (xscl1 != xscl2) {
            {
                clascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    if (rwork[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[i] <= (rwork[1_i32] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[(i + 1)] <= (rwork[i] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    csscal(n, (one / rwork[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                rwork[(n + i)] = (one / rwork[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = (T::new(rwork[(n + i)], zero) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            cgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                cone,
                y,
                ldy,
                w,
                ldw,
                czero,
                z,
                ldz,
            )?;
        }
        {
            clacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            cgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                k,
                m,
                cone,
                x,
                ldx,
                z,
                ldz,
                czero,
                s,
                lds,
            )?;
        }
    } else {
        {
            cgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                n,
                m,
                cone,
                x,
                ldx,
                y,
                ldy,
                czero,
                z,
                ldz,
            )?;
        }
        {
            cgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                cone,
                z,
                ldz,
                w,
                ldw,
                czero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    clacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    clacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = cgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = cgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    cgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    cgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        s,
                        lds,
                    )?;
                }
                {
                    cgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        cone,
                        y,
                        ldy,
                        s,
                        lds,
                        czero,
                        z,
                        ldz,
                    )?;
                }
                {
                    clacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        clacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                cgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    cone,
                    z,
                    ldz,
                    w,
                    ldw,
                    czero,
                    s,
                    lds,
                )?;
            }
            {
                cgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    cone,
                    y,
                    ldy,
                    s,
                    lds,
                    czero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                cgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    cone,
                    x,
                    ldx,
                    w,
                    ldw,
                    czero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        caxpy(m, neg(eigs[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = scnrm2(m, &w2_, 1);
                        r_
                    };
                    i += st_;
                }
            }
        }
    }
    if (whtsvd == 4) {
        rwork[(n + 1)] = xscl1;
        rwork[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
    }

    Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]))
}

/// Complex Single Precision implementation of `cgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cgedmd(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut y: &mut Fa<Complex<f32>>,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    mut eigs: &mut Fa<Complex<f32>>,
    mut z: &mut Fa<Complex<f32>>,
    ldz: i32,
    mut res: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut w: &mut Fa<Complex<f32>>,
    ldw: i32,
    mut s: &mut Fa<Complex<f32>>,
    lds: i32,
    mut zwork: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut liwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lzwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f32 = zero;
    let mut rootsc: f32 = zero;
    let mut scale: f32 = zero;
    let mut small: f32 = zero;
    let mut ssum: f32 = zero;
    let mut xscl1: f32 = zero;
    let mut xscl2: f32 = zero;
    let mut tbig: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvj: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lzwork = zwork.len() as i32;
    lrwork = rwork.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = (((lzwork == -(1)) || (liwork == -(1))) || (lrwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(17);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(20);
    } else if (ldw < n) {
        info = -(22);
    } else if (lds < n) {
        info = -(24);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                rwork[1_i32] = fr(1);
                zwork[1_i32] = T::from_real(fr(2));
                zwork[2_i32] = T::from_real(fr(2));
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        iminwr = 1;
        mlrwrk = imax(1, n);
        mlwork = 2;
        olwork = 2;
        if (whtsvd == 1) {
            mwrsvd = imax(1, ((2 * imin(m, n)) + imax(m, n)));
            mlwork = imax(mlwork, mwrsvd);
            mlrwrk = imax(mlrwrk, (n + (5 * imin(m, n))));
            if lquery {
                {
                    let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvd);
            }
        } else if (whtsvd == 2) {
            mwrsdd = ((((2 * imin(m, n)) * imin(m, n)) + (2 * imin(m, n))) + imax(m, n));
            mlwork = imax(mlwork, mwrsdd);
            iminwr = (8 * imin(m, n));
            mlrwrk = imax(
                mlrwrk,
                (n + imax(
                    imax(
                        (((5 * imin(m, n)) * imin(m, n)) + (7 * imin(m, n))),
                        (((5 * imin(m, n)) * imin(m, n)) + (5 * imin(m, n))),
                    ),
                    ((((2 * imax(m, n)) * imin(m, n)) + ((2 * imin(m, n)) * imin(m, n)))
                        + imin(m, n)),
                )),
            );
            if lquery {
                {
                    let q_ = cgesdd_work_size(SvdJob::Overwrite, m, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi((zwork[1_i32]).real_part()));
                olwork = imax(olwork, lwrsdd);
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    cgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                zwork[1_i32] = w1_;
                zwork[2_i32] = w2_;
                rdummy[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvq);
            mlrwrk = imax(mlrwrk, (n + toi(rdummy[1_i32])));
            if lquery {
                lwrsvq = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvq);
            }
        } else if (whtsvd == 4) {
            {
                let (mw_, mr_, mi_) = cgejsv_work_size(
                    JsvAccuracy::RowPivot,
                    JsvLeft::Thin,
                    JsvRight::Jacobi,
                    false,
                    m,
                    n,
                );
                iwork[1_i32] = mi_ as i32;
                zwork[1_i32] = T::from_real(fr(mw_ as i32));
                zwork[2_i32] = T::from_real(fr(mw_ as i32));
                rdummy[1_i32] = fr(mr_ as i32);
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvj = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvj);
            mlrwrk = imax(mlrwrk, (n + imax(7, toi(rdummy[1_i32]))));
            if lquery {
                lwrsvj = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvj);
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        mwrkev = imax(1, (2 * n));
        mlwork = imax(mlwork, mwrkev);
        mlrwrk = imax(mlrwrk, (n + (2 * n)));
        if lquery {
            if wntzl {
                {
                    let q_ = cgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = cgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, lwrkev);
            olwork = imax(2, olwork);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(30);
        }
        if ((lrwork < mlrwrk) && (!(lquery))) {
            info = -(28);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(26);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        rwork[1_i32] = fr(mlrwrk);
        zwork[1_i32] = T::new(fr(mlwork), zero);
        zwork[2_i32] = T::new(fr(olwork), zero);
        {
            return Ok((k, info));
        }
    }
    ofl = (slamch(MachineParam::OverflowThreshold) * slamch(MachineParam::Precision));
    small = slamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    classq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((k, info));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        csscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        clascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldy,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = icamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    classq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = sisnan(scale);
                    r_
                } || {
                    let r_ = sisnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        csscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldx).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx).max(1)
                                - 1)
                                / (ldx).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        clascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldx,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = icamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = cgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(rwork, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (iwork.len() as i32 - 0).max(1);
            let mut w6_ = vwin(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w6_o = w6_.clone();
            let r_ = cgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
            vput_(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w6_,
                &w6_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = (lrwork - n).max(1);
            let mut w10_ = vwin(rwork, ((n + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let t_ = cgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, rwork, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, zwork, &mut w10_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(rwork, ((n + 1) - 1), w10_n, &w10_, &w10_o);
        }
        {
            clacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(rwork, 0, sva_n);
            let sva_o = sva_.clone();
            let rw__off = ((n + 1) - 1);
            let rw__n = rwork.len() as i32 - rw__off;
            let mut rw_ = vwin(rwork, rw__off, rw__n);
            let rw__o = rw_.clone();
            let r_ = cgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Keep,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                zwork,
                &mut rw_,
                iwork,
            )?;
            info1 = r_;
            vput_(rwork, 0, sva_n, &sva_, &sva_o);
            vput_(rwork, rw__off, rw__n, &rw_, &rw__o);
        }
        {
            clacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = rwork[(n + 1)];
        xscl2 = rwork[(n + 2)];
        if (xscl1 != xscl2) {
            {
                clascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((k, info));
        }
    }
    if (rwork[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[i] <= (rwork[1_i32] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[(i + 1)] <= (rwork[i] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    csscal(n, (one / rwork[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                rwork[(n + i)] = (one / rwork[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = (T::new(rwork[(n + i)], zero) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            cgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                cone,
                y,
                ldy,
                w,
                ldw,
                czero,
                z,
                ldz,
            )?;
        }
        {
            clacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            cgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                k,
                m,
                cone,
                x,
                ldx,
                z,
                ldz,
                czero,
                s,
                lds,
            )?;
        }
    } else {
        {
            cgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                n,
                m,
                cone,
                x,
                ldx,
                y,
                ldy,
                czero,
                z,
                ldz,
            )?;
        }
        {
            cgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                cone,
                z,
                ldz,
                w,
                ldw,
                czero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    clacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    clacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = cgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = cgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((k, info));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    cgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    cgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        s,
                        lds,
                    )?;
                }
                {
                    cgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        cone,
                        y,
                        ldy,
                        s,
                        lds,
                        czero,
                        z,
                        ldz,
                    )?;
                }
                {
                    clacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        clacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                cgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    cone,
                    z,
                    ldz,
                    w,
                    ldw,
                    czero,
                    s,
                    lds,
                )?;
            }
            {
                cgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    cone,
                    y,
                    ldy,
                    s,
                    lds,
                    czero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                cgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    cone,
                    x,
                    ldx,
                    w,
                    ldw,
                    czero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        caxpy(m, neg(eigs[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = scnrm2(m, &w2_, 1);
                        r_
                    };
                    i += st_;
                }
            }
        }
    }
    if (whtsvd == 4) {
        rwork[(n + 1)] = xscl1;
        rwork[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}

/// Complex Double Precision implementation of `zgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zgedmd_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    ldz: i32,
    ldb: i32,
    ldw: i32,
    lds: i32,
) -> Result<(i32, f64, Complex<f64>, Complex<f64>)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut eigs_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 2], &[2]);
    let eigs = &mut eigs_s;
    let mut z_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut w_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let w = &mut w_s;
    let mut s_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut zwork_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 2], &[2]);
    let zwork = &mut zwork_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut liwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lzwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f64 = zero;
    let mut rootsc: f64 = zero;
    let mut scale: f64 = zero;
    let mut small: f64 = zero;
    let mut ssum: f64 = zero;
    let mut xscl1: f64 = zero;
    let mut xscl2: f64 = zero;
    let mut tbig: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvj: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lzwork = -1;
    liwork = -1;
    lrwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = (((lzwork == -(1)) || (liwork == -(1))) || (lrwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(17);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(20);
    } else if (ldw < n) {
        info = -(22);
    } else if (lds < n) {
        info = -(24);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                rwork[1_i32] = fr(1);
                zwork[1_i32] = T::from_real(fr(2));
                zwork[2_i32] = T::from_real(fr(2));
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
            }
        }
        iminwr = 1;
        mlrwrk = imax(1, n);
        mlwork = 2;
        olwork = 2;
        if (whtsvd == 1) {
            mwrsvd = imax(1, ((2 * imin(m, n)) + imax(m, n)));
            mlwork = imax(mlwork, mwrsvd);
            mlrwrk = imax(mlrwrk, (n + (5 * imin(m, n))));
            if lquery {
                {
                    let q_ = zgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvd);
            }
        } else if (whtsvd == 2) {
            mwrsdd = ((((2 * imin(m, n)) * imin(m, n)) + (2 * imin(m, n))) + imax(m, n));
            mlwork = imax(mlwork, mwrsdd);
            iminwr = (8 * imin(m, n));
            mlrwrk = imax(
                mlrwrk,
                (n + imax(
                    imax(
                        (((5 * imin(m, n)) * imin(m, n)) + (7 * imin(m, n))),
                        (((5 * imin(m, n)) * imin(m, n)) + (5 * imin(m, n))),
                    ),
                    ((((2 * imax(m, n)) * imin(m, n)) + ((2 * imin(m, n)) * imin(m, n)))
                        + imin(m, n)),
                )),
            );
            if lquery {
                {
                    let q_ = zgesdd_work_size(SvdJob::Overwrite, m, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi((zwork[1_i32]).real_part()));
                olwork = imax(olwork, lwrsdd);
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    zgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                zwork[1_i32] = w1_;
                zwork[2_i32] = w2_;
                rdummy[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvq);
            mlrwrk = imax(mlrwrk, (n + toi(rdummy[1_i32])));
            if lquery {
                lwrsvq = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvq);
            }
        } else if (whtsvd == 4) {
            {
                let (mw_, mr_, mi_) = zgejsv_work_size(
                    JsvAccuracy::RowPivot,
                    JsvLeft::Thin,
                    JsvRight::Jacobi,
                    false,
                    m,
                    n,
                );
                iwork[1_i32] = mi_ as i32;
                zwork[1_i32] = T::from_real(fr(mw_ as i32));
                zwork[2_i32] = T::from_real(fr(mw_ as i32));
                rdummy[1_i32] = fr(mr_ as i32);
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvj = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvj);
            mlrwrk = imax(mlrwrk, (n + imax(7, toi(rdummy[1_i32]))));
            if lquery {
                lwrsvj = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvj);
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        mwrkev = imax(1, (2 * n));
        mlwork = imax(mlwork, mwrkev);
        mlrwrk = imax(mlrwrk, (n + (2 * n)));
        if lquery {
            if wntzl {
                {
                    let q_ = zgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = zgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, lwrkev);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(30);
        }
        if ((lrwork < mlrwrk) && (!(lquery))) {
            info = -(28);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(26);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        rwork[1_i32] = fr(mlrwrk);
        zwork[1_i32] = T::from_real(fr(mlwork));
        zwork[2_i32] = T::from_real(fr(olwork));
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    ofl = dlamch(MachineParam::OverflowThreshold);
    small = dlamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    zlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zdscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        zlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldy,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = izamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    zlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zdscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldx).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx).max(1)
                                - 1)
                                / (ldx).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        zlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldx,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = izamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = zgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(rwork, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (iwork.len() as i32 - 0).max(1);
            let mut w6_ = vwin(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w6_o = w6_.clone();
            let r_ = zgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
            vput_(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w6_,
                &w6_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = (lrwork - n).max(1);
            let mut w10_ = vwin(rwork, ((n + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let t_ = zgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, rwork, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, zwork, &mut w10_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(rwork, ((n + 1) - 1), w10_n, &w10_, &w10_o);
        }
        {
            zlacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(rwork, 0, sva_n);
            let sva_o = sva_.clone();
            let rw__off = ((n + 1) - 1);
            let rw__n = rwork.len() as i32 - rw__off;
            let mut rw_ = vwin(rwork, rw__off, rw__n);
            let rw__o = rw_.clone();
            let r_ = zgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Kill,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                zwork,
                &mut rw_,
                iwork,
            )?;
            info1 = r_;
            vput_(rwork, 0, sva_n, &sva_, &sva_o);
            vput_(rwork, rw__off, rw__n, &rw_, &rw__o);
        }
        {
            zlacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = rwork[(n + 1)];
        xscl2 = rwork[(n + 2)];
        if (xscl1 != xscl2) {
            {
                zlascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    if (rwork[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[i] <= (rwork[1_i32] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[(i + 1)] <= (rwork[i] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zdscal(n, (one / rwork[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                rwork[(n + i)] = (one / rwork[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = (T::new(rwork[(n + i)], zero) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            zgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                cone,
                y,
                ldy,
                w,
                ldw,
                czero,
                z,
                ldz,
            )?;
        }
        {
            zlacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            zgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                k,
                m,
                cone,
                x,
                ldx,
                z,
                ldz,
                czero,
                s,
                lds,
            )?;
        }
    } else {
        {
            zgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                n,
                m,
                cone,
                x,
                ldx,
                y,
                ldy,
                czero,
                z,
                ldz,
            )?;
        }
        {
            zgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                cone,
                z,
                ldz,
                w,
                ldw,
                czero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    zlacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    zlacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = zgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = zgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    zgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    zgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        s,
                        lds,
                    )?;
                }
                {
                    zgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        cone,
                        y,
                        ldy,
                        s,
                        lds,
                        czero,
                        z,
                        ldz,
                    )?;
                }
                {
                    zlacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        zlacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                zgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    cone,
                    z,
                    ldz,
                    w,
                    ldw,
                    czero,
                    s,
                    lds,
                )?;
            }
            {
                zgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    cone,
                    y,
                    ldy,
                    s,
                    lds,
                    czero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                zgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    cone,
                    x,
                    ldx,
                    w,
                    ldw,
                    czero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        zaxpy(m, neg(eigs[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = dznrm2(m, &w2_, 1);
                        r_
                    };
                    i += st_;
                }
            }
        }
    }
    if (whtsvd == 4) {
        rwork[(n + 1)] = xscl1;
        rwork[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]));
    }

    Ok((iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32]))
}

/// Complex Double Precision implementation of `zgedmd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zgedmd(
    jobs: char,
    jobz: char,
    jobr: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut y: &mut Fa<Complex<f64>>,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    mut eigs: &mut Fa<Complex<f64>>,
    mut z: &mut Fa<Complex<f64>>,
    ldz: i32,
    mut res: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut w: &mut Fa<Complex<f64>>,
    ldw: i32,
    mut s: &mut Fa<Complex<f64>>,
    lds: i32,
    mut zwork: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut liwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lzwork: i32 = 0;
    let mut k: i32 = 0;
    let mut info: i32 = 0;
    let mut ofl: f64 = zero;
    let mut rootsc: f64 = zero;
    let mut scale: f64 = zero;
    let mut small: f64 = zero;
    let mut ssum: f64 = zero;
    let mut xscl1: f64 = zero;
    let mut xscl2: f64 = zero;
    let mut tbig: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut info2: i32 = 0;
    let mut lwrkev: i32 = 0;
    let mut lwrsdd: i32 = 0;
    let mut lwrsvd: i32 = 0;
    let mut lwrsvj: i32 = 0;
    let mut lwrsvq: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mwrkev: i32 = 0;
    let mut mwrsdd: i32 = 0;
    let mut mwrsvd: i32 = 0;
    let mut mwrsvj: i32 = 0;
    let mut mwrsvq: i32 = 0;
    let mut numrnk: i32 = 0;
    let mut olwork: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut badxy: bool = false;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wntex: bool = false;
    let mut wntref: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut transt: Trans = Trans::NoTranspose;
    let mut wntzl: bool = false;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lzwork = zwork.len() as i32;
    lrwork = rwork.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    info = 0;
    lquery = (((lzwork == -(1)) || (liwork == -(1))) || (lrwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !((wntvec || lsame(jobz, 'N')) || lsame(jobz, 'F')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && (!(wntvec)))) {
        info = -(3);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(4);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (ldx < m) {
        info = -(9);
    } else if (ldy < m) {
        info = -(11);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(12);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(13);
    } else if (ldz < m) {
        info = -(17);
    } else if ((wntref || wntex) && (ldb < m)) {
        info = -(20);
    } else if (ldw < n) {
        info = -(22);
    } else if (lds < n) {
        info = -(24);
    }
    if (info == 0) {
        if (n == 0) {
            if lquery {
                iwork[1_i32] = 1;
                rwork[1_i32] = fr(1);
                zwork[1_i32] = T::from_real(fr(2));
                zwork[2_i32] = T::from_real(fr(2));
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        iminwr = 1;
        mlrwrk = imax(1, n);
        mlwork = 2;
        olwork = 2;
        if (whtsvd == 1) {
            mwrsvd = imax(1, ((2 * imin(m, n)) + imax(m, n)));
            mlwork = imax(mlwork, mwrsvd);
            mlrwrk = imax(mlrwrk, (n + (5 * imin(m, n))));
            if lquery {
                {
                    let q_ = zgesvd_work_size(SvdJob::Overwrite, SvdJob::Leading, m, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsvd = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvd);
            }
        } else if (whtsvd == 2) {
            mwrsdd = ((((2 * imin(m, n)) * imin(m, n)) + (2 * imin(m, n))) + imax(m, n));
            mlwork = imax(mlwork, mwrsdd);
            iminwr = (8 * imin(m, n));
            mlrwrk = imax(
                mlrwrk,
                (n + imax(
                    imax(
                        (((5 * imin(m, n)) * imin(m, n)) + (7 * imin(m, n))),
                        (((5 * imin(m, n)) * imin(m, n)) + (5 * imin(m, n))),
                    ),
                    ((((2 * imax(m, n)) * imin(m, n)) + ((2 * imin(m, n)) * imin(m, n)))
                        + imin(m, n)),
                )),
            );
            if lquery {
                {
                    let q_ = zgesdd_work_size(SvdJob::Overwrite, m, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                lwrsdd = imax(mwrsdd, toi((zwork[1_i32]).real_part()));
                olwork = imax(olwork, lwrsdd);
            }
        } else if (whtsvd == 3) {
            {
                let (i_, w1_, w2_, r1_) =
                    zgesvdq_work_size('H', 'P', 'N', 'R', 'R', m, n, ldx, ldz, ldw)?;
                iwork[1_i32] = i_;
                zwork[1_i32] = w1_;
                zwork[2_i32] = w2_;
                rdummy[1_i32] = r1_;
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvq = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvq);
            mlrwrk = imax(mlrwrk, (n + toi(rdummy[1_i32])));
            if lquery {
                lwrsvq = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvq);
            }
        } else if (whtsvd == 4) {
            {
                let (mw_, mr_, mi_) = zgejsv_work_size(
                    JsvAccuracy::RowPivot,
                    JsvLeft::Thin,
                    JsvRight::Jacobi,
                    false,
                    m,
                    n,
                );
                iwork[1_i32] = mi_ as i32;
                zwork[1_i32] = T::from_real(fr(mw_ as i32));
                zwork[2_i32] = T::from_real(fr(mw_ as i32));
                rdummy[1_i32] = fr(mr_ as i32);
                info1 = 0;
            }
            iminwr = iwork[1_i32];
            mwrsvj = toi((zwork[2_i32]).real_part());
            mlwork = imax(mlwork, mwrsvj);
            mlrwrk = imax(mlrwrk, (n + imax(7, toi(rdummy[1_i32]))));
            if lquery {
                lwrsvj = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, lwrsvj);
            }
        }
        if ((wntvec || wntex) || lsame(jobz, 'F')) {
            wntzl = true;
        } else {
            wntzl = false;
        }
        mwrkev = imax(1, (2 * n));
        mlwork = imax(mlwork, mwrkev);
        mlrwrk = imax(mlrwrk, (n + (2 * n)));
        if lquery {
            if wntzl {
                {
                    let q_ = zgeev_work_size(EigJob::NoVectors, EigJob::Vectors, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            } else {
                {
                    let q_ = zgeev_work_size(EigJob::NoVectors, EigJob::NoVectors, n);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
            }
            lwrkev = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, lwrkev);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(30);
        }
        if ((lrwork < mlrwrk) && (!(lquery))) {
            info = -(28);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(26);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        rwork[1_i32] = fr(mlrwrk);
        zwork[1_i32] = T::from_real(fr(mlwork));
        zwork[2_i32] = T::from_real(fr(olwork));
        {
            return Ok((k, info));
        }
    }
    ofl = dlamch(MachineParam::OverflowThreshold);
    small = dlamch(MachineParam::SafeMin);
    badxy = false;
    if sccolx {
        k = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        x,
                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                        i32::min(
                            x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    zlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldx).max(1),
                                (((x.len() as i32
                                    - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldx).max(1)
                                    - 1)
                                    / (ldx).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldx,
                            )?;
                            info2 = 0;
                            mput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                    k = (k + 1);
                }
                i += st_;
            }
        }
        if (k == n) {
            k = 0;
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((k, info));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zdscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldy).max(1),
                            (((y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                .max(1)
                                + (ldy).max(1)
                                - 1)
                                / (ldy).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        zlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldy,
                        )?;
                        info2 = 0;
                        mput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (y[(
                    {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = izamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                    if lsame(jobs, 'C') {
                        {
                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(m, zero, &mut w2_, 1);
                            vput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                }
                i += st_;
            }
        }
    }
    if sccoly {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ssum = one;
                scale = zero;
                {
                    let w2_ = vwin(
                        y,
                        (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                        i32::min(
                            y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    zlassq(m, &w2_, 1, &mut scale, &mut ssum);
                }
                if ({
                    let r_ = disnan(scale);
                    r_
                } || {
                    let r_ = disnan(ssum);
                    r_
                }) {
                    k = 0;
                    info = -(10);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                }
                if ((scale != zero) && (ssum != zero)) {
                    rootsc = (ssum).sqrt();
                    tbig = ofl;
                    if (rootsc > one) {
                        tbig = (ofl / rootsc);
                    }
                    if (scale >= tbig) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                scale,
                                (one / rootsc),
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rwork[i] = -(scale * (rootsc / fr(m)));
                    } else {
                        rwork[i] = (scale * rootsc);
                        {
                            let (w2_ld, w2_c) = (
                                (ldy).max(1),
                                (((y.len() as i32
                                    - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldy).max(1)
                                    - 1)
                                    / (ldy).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                            );
                            let w2_o = w2_.clone();
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                rwork[i],
                                one,
                                m,
                                1,
                                &mut w2_,
                                ldy,
                            )?;
                            info2 = 0;
                            mput_(
                                y,
                                (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                } else {
                    rwork[i] = zero;
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] > zero) {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zdscal(m, (one / rwork[i]), &mut w2_, 1);
                        vput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (rwork[i] < zero) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldx).max(1),
                            (((x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx).max(1)
                                - 1)
                                / (ldx).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                        );
                        let w2_o = w2_.clone();
                        zlascl(
                            MatrixType::General,
                            0,
                            0,
                            -(rwork[i]),
                            (one / fr(m)),
                            m,
                            1,
                            &mut w2_,
                            ldx,
                        )?;
                        info2 = 0;
                        mput_(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else if (x[(
                    {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = izamax(m, &w2_, 1);
                        r_
                    },
                    i,
                )]
                    .modulus()
                    != zero)
                {
                    badxy = true;
                }
                i += st_;
            }
        }
    }
    numrnk = n;
    if (whtsvd == 1) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
            );
            let w4_o = w4_.clone();
            let r_ = zgesvd(
                SvdJob::Overwrite,
                SvdJob::Leading,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w4_n, i32::max(1, 5 * i32::min((m), (n)))),
                &w4_,
                &w4_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 2) {
        {
            let w2_n = (lzwork).max(1);
            let mut w2_ = vwin(zwork, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w4_ = vwin(rwork, ((n + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (iwork.len() as i32 - 0).max(1);
            let mut w6_ = vwin(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
            );
            let w6_o = w6_.clone();
            let r_ = zgesdd(
                SvdJob::Overwrite,
                m,
                n,
                x,
                ldx,
                rwork,
                b,
                ldb,
                w,
                ldw,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            vput_(zwork, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
            vput_(
                iwork,
                0,
                i32::min(w6_n, i32::max(1, 8 * i32::min((m), (n)))),
                &w6_,
                &w6_o,
            );
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 3) {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w4_ = mwin(z, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w6_ = mwin(w, 0, w6_ld, w6_c);
            let w6_o = w6_.clone();
            let w8_n = (liwork).max(1);
            let mut w8_ = vwin(iwork, 0, w8_n);
            let w8_o = w8_.clone();
            let w10_n = (lrwork - n).max(1);
            let mut w10_ = vwin(rwork, ((n + 1) - 1), w10_n);
            let w10_o = w10_.clone();
            let t_ = zgesvdq(
                'H', 'P', 'N', 'R', 'R', m, n, &mut w2_, ldx, rwork, &mut w4_, ldz, &mut w6_, ldw,
                &mut w8_, zwork, &mut w10_,
            )?;
            numrnk = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(z, 0, w4_ld, w4_c, &w4_, &w4_o);
            mput_(w, 0, w6_ld, w6_c, &w6_, &w6_o);
            vput_(iwork, 0, w8_n, &w8_, &w8_o);
            vput_(rwork, ((n + 1) - 1), w10_n, &w10_, &w10_o);
        }
        {
            zlacpy(None, m, numrnk, z, ldz, x, ldx);
        }
        transt = Trans::ConjugateTranspose;
    } else if (whtsvd == 4) {
        {
            let sva_n = (n) as i32;
            let mut sva_ = vwin(rwork, 0, sva_n);
            let sva_o = sva_.clone();
            let rw__off = ((n + 1) - 1);
            let rw__n = rwork.len() as i32 - rw__off;
            let mut rw_ = vwin(rwork, rw__off, rw__n);
            let rw__o = rw_.clone();
            let r_ = zgejsv(
                JsvAccuracy::RowPivot,
                JsvLeft::Thin,
                JsvRight::Jacobi,
                JsvRange::Kill,
                false,
                true,
                m,
                n,
                x,
                ldx,
                &mut sva_,
                z,
                ldz,
                w,
                ldw,
                zwork,
                &mut rw_,
                iwork,
            )?;
            info1 = r_;
            vput_(rwork, 0, sva_n, &sva_, &sva_o);
            vput_(rwork, rw__off, rw__n, &rw_, &rw__o);
        }
        {
            zlacpy(None, m, n, z, ldz, x, ldx);
        }
        transt = Trans::NoTranspose;
        xscl1 = rwork[(n + 1)];
        xscl2 = rwork[(n + 2)];
        if (xscl1 != xscl2) {
            {
                zlascl(MatrixType::General, 0, 0, xscl1, xscl2, m, n, y, ldy)?;
                info2 = 0;
            }
        }
    }
    if (info1 > 0) {
        info = 2;
        {
            return Ok((k, info));
        }
    }
    if (rwork[1_i32] == zero) {
        k = 0;
        info = -(8);
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    }
    if (nrnk == -(1)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, numrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[i] <= (rwork[1_i32] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else if (nrnk == -(2)) {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (numrnk - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((rwork[(i + 1)] <= (rwork[i] * tol)) || (rwork[i] <= small)) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    } else {
        k = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrnk, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (rwork[i] <= small) {
                    break;
                }
                k = (k + 1);
                i += st_;
            }
        }
    }
    if (transt == Trans::NoTranspose) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zdscal(n, (one / rwork[i]), &mut w2_, 1);
                    vput_(
                        w,
                        (1 - 1 + (i - 1) * (w.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                rwork[(n + i)] = (one / rwork[i]);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        w[(i, j)] = (T::new(rwork[(n + i)], zero) * w[(i, j)]);
                        i += st_;
                    }
                }
                j += st_;
            }
        }
    }
    if wntref {
        {
            zgemm(
                Trans::NoTranspose,
                transt,
                m,
                k,
                n,
                cone,
                y,
                ldy,
                w,
                ldw,
                czero,
                z,
                ldz,
            )?;
        }
        {
            zlacpy(None, m, k, z, ldz, b, ldb);
        }
        {
            zgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                k,
                m,
                cone,
                x,
                ldx,
                z,
                ldz,
                czero,
                s,
                lds,
            )?;
        }
    } else {
        {
            zgemm(
                Trans::ConjugateTranspose,
                Trans::NoTranspose,
                k,
                n,
                m,
                cone,
                x,
                ldx,
                y,
                ldy,
                czero,
                z,
                ldz,
            )?;
        }
        {
            zgemm(
                Trans::NoTranspose,
                transt,
                k,
                k,
                n,
                cone,
                z,
                ldz,
                w,
                ldw,
                czero,
                s,
                lds,
            )?;
        }
        if (wntres || wntex) {
            if (transt == Trans::NoTranspose) {
                {
                    zlacpy(None, n, k, w, ldw, z, ldz);
                }
            } else {
                {
                    zlacpy(None, k, n, w, ldw, z, ldz);
                }
            }
        }
    }
    if wntzl {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = zgeev(
                EigJob::NoVectors,
                EigJob::Vectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldw).max(1),
                (((w.len() as i32 - 0).max(1) + (ldw).max(1) - 1) / (ldw).max(1)).max(1),
            );
            let mut w2_ = mwin(w, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let w4_n = (lzwork).max(1);
            let mut w4_ = vwin(zwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - ((n + 1) - 1)).max(1);
            let mut w6_ = vwin(rwork, ((n + 1) - 1), i32::min(w6_n, i32::max(1, 2 * (k))));
            let w6_o = w6_.clone();
            let r_ = zgeev(
                EigJob::NoVectors,
                EigJob::NoVectors,
                k,
                s,
                lds,
                eigs,
                w,
                ldw,
                &mut w2_,
                ldw,
                &mut w4_,
                &mut w6_,
            )?;
            info1 = r_;
            mput_(w, 0, w2_ld, w2_c, &w2_, &w2_o);
            vput_(zwork, 0, w4_n, &w4_, &w4_o);
            vput_(
                rwork,
                ((n + 1) - 1),
                i32::min(w6_n, i32::max(1, 2 * (k))),
                &w6_,
                &w6_o,
            );
        }
    }
    if (info1 > 0) {
        info = 3;
        {
            return Ok((k, info));
        }
    }
    if (wntvec || wntex) {
        if wntres {
            if wntref {
                {
                    zgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        y,
                        ldy,
                    )?;
                }
            } else {
                {
                    zgemm(
                        transt,
                        Trans::NoTranspose,
                        n,
                        k,
                        k,
                        cone,
                        z,
                        ldz,
                        w,
                        ldw,
                        czero,
                        s,
                        lds,
                    )?;
                }
                {
                    zgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        k,
                        n,
                        cone,
                        y,
                        ldy,
                        s,
                        lds,
                        czero,
                        z,
                        ldz,
                    )?;
                }
                {
                    zlacpy(None, m, k, z, ldz, y, ldy);
                }
                if wntex {
                    {
                        zlacpy(None, m, k, z, ldz, b, ldb);
                    }
                }
            }
        } else if wntex {
            {
                zgemm(
                    transt,
                    Trans::NoTranspose,
                    n,
                    k,
                    k,
                    cone,
                    z,
                    ldz,
                    w,
                    ldw,
                    czero,
                    s,
                    lds,
                )?;
            }
            {
                zgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n,
                    cone,
                    y,
                    ldy,
                    s,
                    lds,
                    czero,
                    b,
                    ldb,
                )?;
            }
        }
        if wntvec {
            {
                zgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    k,
                    cone,
                    x,
                    ldx,
                    w,
                    ldw,
                    czero,
                    z,
                    ldz,
                )?;
            }
        }
        if wntres {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let w2_ = vwin(
                            z,
                            (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                            i32::min(
                                z.len() as i32 - (1 - 1 + (i - 1) * (z.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        zaxpy(m, neg(eigs[i]), &w2_, 1, &mut w4_, 1);
                        vput_(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    res[i] = {
                        let w2_ = vwin(
                            y,
                            (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                            i32::min(
                                y.len() as i32 - (1 - 1 + (i - 1) * (y.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = dznrm2(m, &w2_, 1);
                        r_
                    };
                    i += st_;
                }
            }
        }
    }
    if (whtsvd == 4) {
        rwork[(n + 1)] = xscl1;
        rwork[(n + 2)] = xscl2;
    }
    if !(badxy) {
        info = 0;
    } else {
        info = 4;
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}
