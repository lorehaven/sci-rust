//! `orbdb6` / `unbdb6` (s, d, c, z) and their workspace queries.

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::approx_constant,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::float_cmp,
    clippy::fn_params_excessive_bools,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::imprecise_flops,
    clippy::items_after_statements,
    clippy::suboptimal_flops,
    clippy::unreadable_literal,
    clippy::while_float,
    unreachable_code
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::error::{LapackError, Result};
use crate::helpers::win::rview;
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Trans;

type Fa<T> = FortranArray<T>;

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

/// Fortran `INT(x)` of a real.
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

/// Real Single Precision implementation of `sorbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorbdb6_work_size(
    m1: i32,
    m2: i32,
    n: i32,
    incx1: i32,
    incx2: i32,
    ldq1: i32,
    ldq2: i32,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let x1 = &mut x1_s;
    let mut x2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let x2 = &mut x2_s;
    let mut q1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q1 = &mut q1_s;
    let mut q2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q2 = &mut q2_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f32 = zero;
    let mut norm: f32 = zero;
    let mut norm_new: f32 = zero;
    let mut scl: f32 = zero;
    let mut ssq: f32 = zero;
    lwork = -1;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    eps = slamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        slassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        slassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            sgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        sgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        slassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        slassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = zero;
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            sgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        sgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        slassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        slassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sorbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorbdb6(
    m1: i32,
    m2: i32,
    n: i32,
    mut x1: &mut Fa<f32>,
    incx1: i32,
    mut x2: &mut Fa<f32>,
    incx2: i32,
    q1: &Fa<f32>,
    ldq1: i32,
    q2: &Fa<f32>,
    ldq2: i32,
    mut work: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f32 = zero;
    let mut norm: f32 = zero;
    let mut norm_new: f32 = zero;
    let mut scl: f32 = zero;
    let mut ssq: f32 = zero;
    lwork = work.len() as i32;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    eps = slamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        slassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        slassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            sgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        sgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        slassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        slassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(());
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
        {
            return Ok(());
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = zero;
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            sgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        sgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        sgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        slassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        slassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dorbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorbdb6_work_size(
    m1: i32,
    m2: i32,
    n: i32,
    incx1: i32,
    incx2: i32,
    ldq1: i32,
    ldq2: i32,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let x1 = &mut x1_s;
    let mut x2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let x2 = &mut x2_s;
    let mut q1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q1 = &mut q1_s;
    let mut q2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q2 = &mut q2_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f64 = zero;
    let mut norm: f64 = zero;
    let mut norm_new: f64 = zero;
    let mut scl: f64 = zero;
    let mut ssq: f64 = zero;
    lwork = -1;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    eps = dlamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        dlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        dlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            dgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        dgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        dlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        dlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = zero;
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            dgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        dgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        dlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        dlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dorbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorbdb6(
    m1: i32,
    m2: i32,
    n: i32,
    mut x1: &mut Fa<f64>,
    incx1: i32,
    mut x2: &mut Fa<f64>,
    incx2: i32,
    q1: &Fa<f64>,
    ldq1: i32,
    q2: &Fa<f64>,
    ldq2: i32,
    mut work: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f64 = zero;
    let mut norm: f64 = zero;
    let mut norm_new: f64 = zero;
    let mut scl: f64 = zero;
    let mut ssq: f64 = zero;
    lwork = work.len() as i32;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    eps = dlamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        dlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        dlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            dgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        dgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        dlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        dlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(());
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
        {
            return Ok(());
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = zero;
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = zero;
                i += st_;
            }
        }
    } else {
        {
            dgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                one,
                q1,
                ldq1,
                x1,
                incx1,
                zero,
                work,
                1,
            )?;
        }
    }
    {
        dgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            one,
            q2,
            ldq2,
            x2,
            incx2,
            one,
            work,
            1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m1,
            n,
            lit(-1.0),
            q1,
            ldq1,
            work,
            1,
            one,
            x1,
            incx1,
        )?;
    }
    {
        dgemv(
            Trans::NoTranspose,
            m2,
            n,
            lit(-1.0),
            q2,
            ldq2,
            work,
            1,
            one,
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        dlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        dlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = zero;
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = zero;
                ix += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `cunbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cunbdb6_work_size(
    m1: i32,
    m2: i32,
    n: i32,
    incx1: i32,
    incx2: i32,
    ldq1: i32,
    ldq2: i32,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let x1 = &mut x1_s;
    let mut x2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let x2 = &mut x2_s;
    let mut q1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q1 = &mut q1_s;
    let mut q2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q2 = &mut q2_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f32 = zero;
    let mut norm: f32 = zero;
    let mut norm_new: f32 = zero;
    let mut scl: f32 = zero;
    let mut ssq: f32 = zero;
    lwork = -1;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    eps = slamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        classq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        classq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            cgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        cgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        classq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        classq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = T::from_real(zero);
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            cgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        cgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        classq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        classq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cunbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cunbdb6(
    m1: i32,
    m2: i32,
    n: i32,
    mut x1: &mut Fa<Complex<f32>>,
    incx1: i32,
    mut x2: &mut Fa<Complex<f32>>,
    incx2: i32,
    q1: &Fa<Complex<f32>>,
    ldq1: i32,
    q2: &Fa<Complex<f32>>,
    ldq2: i32,
    mut work: &mut Fa<Complex<f32>>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f32 = zero;
    let mut norm: f32 = zero;
    let mut norm_new: f32 = zero;
    let mut scl: f32 = zero;
    let mut ssq: f32 = zero;
    lwork = work.len() as i32;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    eps = slamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        classq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        classq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            cgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        cgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        classq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        classq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(());
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            return Ok(());
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = T::from_real(zero);
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            cgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        cgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        cgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        classq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        classq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zunbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zunbdb6_work_size(
    m1: i32,
    m2: i32,
    n: i32,
    incx1: i32,
    incx2: i32,
    ldq1: i32,
    ldq2: i32,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let x1 = &mut x1_s;
    let mut x2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let x2 = &mut x2_s;
    let mut q1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q1 = &mut q1_s;
    let mut q2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q2 = &mut q2_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f64 = zero;
    let mut norm: f64 = zero;
    let mut norm_new: f64 = zero;
    let mut scl: f64 = zero;
    let mut ssq: f64 = zero;
    lwork = -1;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    eps = dlamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        zlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        zlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            zgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        zgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        zlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        zlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = T::from_real(zero);
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            zgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        zgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        zlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        zlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zunbdb6`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zunbdb6(
    m1: i32,
    m2: i32,
    n: i32,
    mut x1: &mut Fa<Complex<f64>>,
    incx1: i32,
    mut x2: &mut Fa<Complex<f64>>,
    incx2: i32,
    q1: &Fa<Complex<f64>>,
    ldq1: i32,
    q2: &Fa<Complex<f64>>,
    ldq2: i32,
    mut work: &mut Fa<Complex<f64>>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut i: i32 = 0;
    let mut ix: i32 = 0;
    let mut eps: f64 = zero;
    let mut norm: f64 = zero;
    let mut norm_new: f64 = zero;
    let mut scl: f64 = zero;
    let mut ssq: f64 = zero;
    lwork = work.len() as i32;
    info = 0;
    if (m1 < 0) {
        info = -(1);
    } else if (m2 < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (incx1 < 1) {
        info = -(5);
    } else if (incx2 < 1) {
        info = -(7);
    } else if (ldq1 < imax(1, m1)) {
        info = -(9);
    } else if (ldq2 < imax(1, m2)) {
        info = -(11);
    } else if (lwork < n) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    eps = dlamch(MachineParam::Precision);
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        zlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        zlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm = (scl * (ssq).sqrt());
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            zgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        zgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        zlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        zlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new >= (lit(0.83) * norm)) {
        {
            return Ok(());
        }
    }
    if (norm_new <= ((fr(n) * eps) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            return Ok(());
        }
    }
    norm = norm_new;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[i] = T::from_real(zero);
            i += st_;
        }
    }
    if (m1 == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = T::from_real(zero);
                i += st_;
            }
        }
    } else {
        {
            zgemv(
                Trans::ConjugateTranspose,
                m1,
                n,
                T::from_real(one),
                q1,
                ldq1,
                x1,
                incx1,
                T::from_real(zero),
                work,
                1,
            )?;
        }
    }
    {
        zgemv(
            Trans::ConjugateTranspose,
            m2,
            n,
            T::from_real(one),
            q2,
            ldq2,
            x2,
            incx2,
            T::from_real(one),
            work,
            1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m1,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q1,
            ldq1,
            work,
            1,
            T::from_real(one),
            x1,
            incx1,
        )?;
    }
    {
        zgemv(
            Trans::NoTranspose,
            m2,
            n,
            T::new(lit(-1.0), lit(0.0)),
            q2,
            ldq2,
            work,
            1,
            T::from_real(one),
            x2,
            incx2,
        )?;
    }
    scl = zero;
    ssq = zero;
    {
        let ow2_ = 0;

        zlassq(m1, &rview(x1.get_data(), ow2_), incx1, &mut scl, &mut ssq);
    }
    {
        let ow2_ = 0;

        zlassq(m2, &rview(x2.get_data(), ow2_), incx2, &mut scl, &mut ssq);
    }
    norm_new = (scl * (ssq).sqrt());
    if (norm_new < (lit(0.83) * norm)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m1 - 1) * incx1)), incx1);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x1[ix] = T::from_real(zero);
                ix += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (1 + ((m2 - 1) * incx2)), incx2);
            ix = lo_;
            while (st_ > 0 && ix <= hi_) || (st_ < 0 && ix >= hi_) {
                x2[ix] = T::from_real(zero);
                ix += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
