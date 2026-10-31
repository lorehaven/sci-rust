//! Triangular band solve, condition estimate and refinement: `tbtrs`, `tbcon`, `tbrfs`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tbtrs` solves `op(A)·X = B` for a triangular band matrix `A`; `tbcon`
//! estimates its reciprocal condition number in the 1- or infinity-norm and
//! `tbrfs` returns the componentwise backward error `berr` and the estimated
//! forward error `ferr` of a computed solution.
//!
//! # Arguments
//! - `uplo`, `trans`, `diag`, `n`, `kd`, `ab`, `ldab`: The band matrix.
//! - `work`, `iwork`/`rwork`: As for `trcon` and `trrfs`.
//!
//! # Errors
//! `tbtrs` validates `n` (4), `kd` (5), `nrhs` (6), `ldab` (8), `ldb` (10);
//! `tbcon` validates `norm` (1), `n` (4), `kd` (5), `ldab` (7); `tbrfs`
//! validates `n` (4), `kd` (5), `nrhs` (6), `ldab` (8), `ldb` (10), `ldx`
//! (12).
//!
//! # Returns
//! `tbtrs`: `Ok(info)`, positive if the diagonal element `info` is zero.
//! `tbcon`: `Ok(rcond)`.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::blas::tbmv::tbmv;
use crate::blas::tbsv::tbsv;
use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, vector};
use crate::helpers::jacobi::Ops;
use crate::helpers::rfs::{
    Consts, backward_error, fa, finish_ferr, scale_by_bounds, update_bounds,
};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lantb::{clantb, dlantb, slantb, zlantb};
use crate::latbs::{clatbs, dlatbs, slatbs, zlatbs};
use crate::options::{Diag, Norm, Trans, Uplo};
use crate::rscl::{drscl, srscl};

macro_rules! tbtrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, kd: i32, nrhs: i32, ab: &FortranArray<$t>,
            ldab: i32, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(4, "N must be non-negative"));
            } else if kd < 0 {
                return Err(LapackError::invalid_argument(5, "KD must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(6, "NRHS must be non-negative"));
            } else if ldab < kd + 1 {
                return Err(LapackError::invalid_argument(8, "LDAB must be at least KD + 1"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(10, "LDB must be at least max(1, N)"));
            }
            if n == 0 {
                return Ok(0);
            }
            let zero = <$t as num_core::Zero>::zero();
            if diag == Diag::NonUnit {
                let row = if uplo == Uplo::Upper { kd as usize } else { 0 };
                for info in 1..=n as usize {
                    if ab.get_data()[row + (info - 1) * ldab as usize] == zero {
                        return Ok(info as i32);
                    }
                }
            }
            let (nu, ldbu) = (n as usize, ldb as usize);
            for j in 0..nrhs as usize {
                let mut col = vector(&b.get_data()[j * ldbu..j * ldbu + nu]);
                tbsv(uplo, trans, diag, n, kd, ab, ldab, &mut col, 1)?;
                b.get_data_mut()[j * ldbu..j * ldbu + nu].copy_from_slice(&col.get_data()[..nu]);
            }
            Ok(0)
        }
    };
}

tbtrs_wrapper!(
    /// Real Single Precision implementation of tbtrs
    stbtrs,
    f32
);
tbtrs_wrapper!(
    /// Real Double Precision implementation of tbtrs
    dtbtrs,
    f64
);
tbtrs_wrapper!(
    /// Complex Single Precision implementation of tbtrs
    ctbtrs,
    Complex<f32>
);
tbtrs_wrapper!(
    /// Complex Double Precision implementation of tbtrs
    ztbtrs,
    Complex<f64>
);

const fn check_tb(norm: Norm, n: i32, kd: i32, ldab: i32) -> Result<bool> {
    let one = match norm {
        Norm::One => true,
        Norm::Inf => false,
        _ => return Err(LapackError::invalid_argument(1, "NORM must be One or Inf")),
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(5, "KD must be non-negative"));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            7,
            "LDAB must be at least KD + 1",
        ));
    }
    Ok(one)
}

macro_rules! tbcon_real {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latbs:ident, $iamax:ident, $rscl:ident, $lantb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, kd: i32, ab: &FortranArray<$r>, ldab: i32,
            work: &mut FortranArray<$r>, iwork: &mut FortranArray<i32>,
        ) -> Result<$r> {
            let onenrm = check_tb(norm, n, kd, ldab)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin) * (1.max(n) as $r);
            // DLANTB uses WORK(1:N) as scratch for the infinity norm.
            let mut scratch = FortranArray::new(&work.get_data()[..nu], &[nu]);
            let anorm = $lantb(norm, uplo, diag, n, kd, ab, ldab, &mut scratch);
            work.get_data_mut()[..nu].copy_from_slice(&scratch.get_data()[..nu]);
            let mut rcond = zero;
            if anorm > zero {
                let wd = work.get_data();
                let mut xv = FortranArray::new(&wd[..nu], &[nu]);
                let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
                let mut cn = FortranArray::new(&wd[2 * nu..3 * nu], &[nu]);
                let mut ainvnm = zero;
                let mut normin = false;
                let kase1 = if onenrm { 1 } else { 2 };
                let mut kase = 0;
                let mut isave = [0i32; 3];
                'outer: {
                    loop {
                        $lacn2(n, &mut vv, &mut xv, iwork, &mut ainvnm, &mut kase, &mut isave);
                        if kase == 0 {
                            break;
                        }
                        let t = if kase == kase1 { Trans::NoTranspose } else { Trans::Transpose };
                        let scale = $latbs(uplo, t, diag, normin, n, kd, ab, ldab, &mut xv, &mut cn)?;
                        normin = true;
                        if scale != one {
                            let ix = $iamax(n, &xv, 1) as usize;
                            let xnorm = xv.get_data()[ix - 1].abs();
                            if scale < xnorm * smlnum || scale == zero {
                                break 'outer;
                            }
                            $rscl(n, scale, &mut xv, 1);
                        }
                    }
                    if ainvnm != zero {
                        rcond = (one / anorm) / ainvnm;
                    }
                }
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
                wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
                wm[2 * nu..3 * nu].copy_from_slice(&cn.get_data()[..nu]);
            }
            Ok(rcond)
        }
    };
}

macro_rules! tbcon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latbs:ident, $iamax:ident, $rscl:ident, $lantb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, kd: i32, ab: &FortranArray<Complex<$r>>, ldab: i32,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<$r> {
            let onenrm = check_tb(norm, n, kd, ldab)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin) * (1.max(n) as $r);
            let mut scratch = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
            let anorm = $lantb(norm, uplo, diag, n, kd, ab, ldab, &mut scratch);
            rwork.get_data_mut()[..nu].copy_from_slice(&scratch.get_data()[..nu]);
            let mut rcond = zero;
            if anorm > zero {
                let wd = work.get_data();
                let mut xv = FortranArray::new(&wd[..nu], &[nu]);
                let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
                let mut cn = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
                let mut ainvnm = zero;
                let mut normin = false;
                let kase1 = if onenrm { 1 } else { 2 };
                let mut kase = 0;
                let mut isave = [0i32; 3];
                'outer: {
                    loop {
                        $lacn2(n, &mut vv, &mut xv, &mut ainvnm, &mut kase, &mut isave);
                        if kase == 0 {
                            break;
                        }
                        let t = if kase == kase1 { Trans::NoTranspose } else { Trans::ConjugateTranspose };
                        let scale = $latbs(uplo, t, diag, normin, n, kd, ab, ldab, &mut xv, &mut cn)?;
                        normin = true;
                        if scale != one {
                            let ix = $iamax(n, &xv, 1) as usize;
                            let z = xv.get_data()[ix - 1];
                            let xnorm = z.re.abs() + z.im.abs();
                            if scale < xnorm * smlnum || scale == zero {
                                break 'outer;
                            }
                            $rscl(n, scale, &mut xv, 1);
                        }
                    }
                    if ainvnm != zero {
                        rcond = (one / anorm) / ainvnm;
                    }
                }
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
                wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
                rwork.get_data_mut()[..nu].copy_from_slice(&cn.get_data()[..nu]);
            }
            Ok(rcond)
        }
    };
}

tbcon_real!(
    /// Real Single Precision implementation of tbcon
    stbcon,
    f32,
    slamch,
    slacn2,
    slatbs,
    isamax,
    srscl,
    slantb
);
tbcon_real!(
    /// Real Double Precision implementation of tbcon
    dtbcon,
    f64,
    dlamch,
    dlacn2,
    dlatbs,
    idamax,
    drscl,
    dlantb
);
tbcon_complex!(
    /// Complex Single Precision implementation of tbcon
    ctbcon,
    f32,
    slamch,
    clacn2,
    clatbs,
    icamax,
    csrscl,
    clantb
);
tbcon_complex!(
    /// Complex Double Precision implementation of tbcon
    ztbcon,
    f64,
    dlamch,
    zlacn2,
    zlatbs,
    izamax,
    zdrscl,
    zlantb
);

macro_rules! tbrfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, kd: i32, nrhs: i32, ab: &FortranArray<$t>, ldab: i32,
            b: &FortranArray<$t>, ldb: i32, x: &FortranArray<$t>, ldx: i32, ferr: &mut FortranArray<$t>,
            berr: &mut FortranArray<$t>, work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<()> {
            let nu = n as usize;
            let (mut res, mut v, mut bnd, mut isgn) = (vec![0.0 as $t; nu], vec![0.0 as $t; nu], vec![0.0 as $t; nu], iwork.get_data()[..nu].to_vec());
            if nu > 0 {
                let wd = work.get_data();
                bnd.copy_from_slice(&wd[..nu]);
                res.copy_from_slice(&wd[nu..2 * nu]);
                v.copy_from_slice(&wd[2 * nu..3 * nu]);
            }
            tbrfs(
                false, uplo, trans, diag, n, kd, nrhs, ab.get_data(), ldab, b.get_data(), ldb, x.get_data(), ldx,
                ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd, &mut isgn,
                |v, x, est, kase, isave, isgn| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    let mut ia = FortranArray::new(&isgn[..], &[isgn.len().max(1)]);
                    $lacn2(v.len() as i32, &mut va, &mut xa, &mut ia, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..v.len()]);
                    x.copy_from_slice(&xa.get_data()[..x.len()]);
                    isgn.copy_from_slice(&ia.get_data()[..isgn.len()]);
                },
            )?;
            if nu > 0 {
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&bnd);
                wm[nu..2 * nu].copy_from_slice(&res);
                wm[2 * nu..3 * nu].copy_from_slice(&v);
                iwork.get_data_mut()[..nu].copy_from_slice(&isgn);
            }
            Ok(())
        }
    };
}

tbrfs_real!(
    /// Real Single Precision implementation of tbrfs
    stbrfs,
    f32,
    slacn2
);
tbrfs_real!(
    /// Real Double Precision implementation of tbrfs
    dtbrfs,
    f64,
    dlacn2
);

macro_rules! tbrfs_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, kd: i32, nrhs: i32, ab: &FortranArray<Complex<$r>>, ldab: i32,
            b: &FortranArray<Complex<$r>>, ldb: i32, x: &FortranArray<Complex<$r>>, ldx: i32,
            ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            let nu = n as usize;
            let z = Complex::new(0.0 as $r, 0.0 as $r);
            let (mut res, mut v, mut bnd, mut isgn) = (vec![z; nu], vec![z; nu], vec![0.0 as $r; nu], Vec::<i32>::new());
            if nu > 0 {
                res.copy_from_slice(&work.get_data()[..nu]);
                v.copy_from_slice(&work.get_data()[nu..2 * nu]);
                bnd.copy_from_slice(&rwork.get_data()[..nu]);
            }
            tbrfs(
                true, uplo, trans, diag, n, kd, nrhs, ab.get_data(), ldab, b.get_data(), ldb, x.get_data(), ldx,
                ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd, &mut isgn,
                |v, x, est, kase, isave, _isgn| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    $lacn2(v.len() as i32, &mut va, &mut xa, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..v.len()]);
                    x.copy_from_slice(&xa.get_data()[..x.len()]);
                },
            )?;
            if nu > 0 {
                work.get_data_mut()[..nu].copy_from_slice(&res);
                work.get_data_mut()[nu..2 * nu].copy_from_slice(&v);
                rwork.get_data_mut()[..nu].copy_from_slice(&bnd);
            }
            Ok(())
        }
    };
}

tbrfs_complex!(
    /// Complex Single Precision implementation of tbrfs
    ctbrfs,
    f32,
    clacn2
);
tbrfs_complex!(
    /// Complex Double Precision implementation of tbrfs
    ztbrfs,
    f64,
    zlacn2
);

fn tbrfs<T, L>(
    complex: bool,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    kd: i32,
    nrhs: i32,
    a: &[T],
    lda: i32,
    b: &[T],
    ldb: i32,
    x: &[T],
    ldx: i32,
    ferr: &mut [T::Real],
    berr: &mut [T::Real],
    res: &mut Vec<T>,
    v: &mut Vec<T>,
    bnd: &mut Vec<T::Real>,
    isgn: &mut Vec<i32>,
    mut lacn2: L,
) -> Result<()>
where
    T: Scalar + Number,
    T::Real: Ops,
    L: FnMut(&mut [T], &mut [T], &mut T::Real, &mut i32, &mut [i32; 3], &mut [i32]),
{
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {
        return bad(4, "N must be non-negative");
    } else if kd < 0 {
        return bad(5, "KD must be non-negative");
    } else if nrhs < 0 {
        return bad(6, "NRHS must be non-negative");
    } else if lda < kd + 1 {
        return bad(8, "LDAB must be at least KD+1");
    } else if ldb < 1.max(n) {
        return bad(10, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(12, "LDX must be at least max(1, N)");
    }
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let (nu, rh, ld, ldbu, ldxu, kdu) = (
        n as usize,
        nrhs as usize,
        lda as usize,
        ldb as usize,
        ldx as usize,
        kd as usize,
    );
    if nu == 0 || rh == 0 {
        for j in 0..rh {
            ferr[j] = zero;
            berr[j] = zero;
        }
        return Ok(());
    }
    let notran = trans == Trans::NoTranspose;
    let upper = uplo == Uplo::Upper;
    let nounit = diag == Diag::NonUnit;
    let (transt, transn) = if complex {
        if notran {
            (Trans::ConjugateTranspose, Trans::NoTranspose)
        } else {
            (Trans::NoTranspose, Trans::ConjugateTranspose)
        }
    } else if notran {
        (Trans::Transpose, trans)
    } else {
        (Trans::NoTranspose, trans)
    };
    let c = Consts::new(
        kdu + 1,
        <T::Real as Ops>::eps(),
        <T::Real as Ops>::safe_min(),
    );
    let mone = T::one().scale_real(-one);
    let am = block(a, 0, ld, ld, nu);
    // |AB(row, k)| with the band storage's row for matrix element (i, k)
    let at = |i: usize, k: usize| {
        let row = if upper { kdu + i - k } else { i - k };
        a[row + k * ld].abs1()
    };
    for j in 0..rh {
        let xo = j * ldxu;
        let bo = j * ldbu;
        // res := op(A)*x - b
        {
            let mut rv = vector(&x[xo..xo + nu]);
            let _ = tbmv(uplo, trans, diag, n, kd, &am, lda, &mut rv, 1);
            res.copy_from_slice(&rv.get_data()[..nu]);
            for i in 0..nu {
                res[i] = res[i] + mone * b[bo + i];
            }
        }
        for i in 0..nu {
            bnd[i] = b[bo + i].abs1();
        }
        if notran {
            if upper {
                for k in 0..nu {
                    let xk = x[xo + k].abs1();
                    let end = if nounit { k + 1 } else { k };
                    for i in k.saturating_sub(kdu)..end {
                        bnd[i] = bnd[i] + at(i, k) * xk;
                    }
                    if !nounit {
                        bnd[k] = bnd[k] + xk;
                    }
                }
            } else {
                for k in 0..nu {
                    let xk = x[xo + k].abs1();
                    let start = if nounit { k } else { k + 1 };
                    for i in start..(k + kdu + 1).min(nu) {
                        bnd[i] = bnd[i] + at(i, k) * xk;
                    }
                    if !nounit {
                        bnd[k] = bnd[k] + xk;
                    }
                }
            }
        } else if upper {
            for k in 0..nu {
                let mut s;
                if nounit {
                    s = zero;
                    for i in k.saturating_sub(kdu)..=k {
                        s = s + at(i, k) * x[xo + i].abs1();
                    }
                } else {
                    s = x[xo + k].abs1();
                    for i in k.saturating_sub(kdu)..k {
                        s = s + at(i, k) * x[xo + i].abs1();
                    }
                }
                bnd[k] = bnd[k] + s;
            }
        } else {
            for k in 0..nu {
                let mut s;
                if nounit {
                    s = zero;
                    for i in k..(k + kdu + 1).min(nu) {
                        s = s + at(i, k) * x[xo + i].abs1();
                    }
                } else {
                    s = x[xo + k].abs1();
                    for i in (k + 1)..(k + kdu + 1).min(nu) {
                        s = s + at(i, k) * x[xo + i].abs1();
                    }
                }
                bnd[k] = bnd[k] + s;
            }
        }
        berr[j] = backward_error(res, bnd, &c);
        update_bounds(res, bnd, &c);
        let mut kase = 0;
        let mut isave = [0i32; 3];
        loop {
            lacn2(v, res, &mut ferr[j], &mut kase, &mut isave, isgn);
            if kase == 0 {
                break;
            }
            let t = if kase == 1 { transt } else { transn };
            if kase == 1 {
                let mut rv = fa(res);
                let _ = tbsv(uplo, t, diag, n, kd, &am, lda, &mut rv, 1);
                res.copy_from_slice(&rv.get_data()[..nu]);
                scale_by_bounds(res, bnd);
            } else {
                scale_by_bounds(res, bnd);
                let mut rv = fa(res);
                let _ = tbsv(uplo, t, diag, n, kd, &am, lda, &mut rv, 1);
                res.copy_from_slice(&rv.get_data()[..nu]);
            }
        }
        finish_ferr(&x[xo..xo + nu], &mut ferr[j]);
    }
    Ok(())
}
