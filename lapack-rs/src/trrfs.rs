//! Provides error bounds for the solution of a triangular system
//! (`strrfs`, `dtrrfs`, `ctrrfs`, `ztrrfs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trrfs` returns the componentwise backward error `berr` and the estimated
//! forward error `ferr` of a computed solution `X` of `op(A)·X = B` with a
//! triangular `A`.
//!
//! # Arguments
//! - `uplo`, `trans`, `diag`, `n`, `nrhs`, `a`, `lda`, `b`, `ldb`, `x`, `ldx`,
//!   `ferr`, `berr`: As usual (`x` is not modified).
//! - `work` (`3n` real / `2n` complex), `iwork` (`n`, real) / `rwork` (`n`,
//!   complex).
//!
//! # Errors
//! Validates `n` (4), `nrhs` (5), `lda` (7), `ldb` (9) and `ldx` (11).

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::trmv::trmv;
use crate::blas::trsv::trsv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, vector};
use crate::helpers::jacobi::Ops;
use crate::helpers::rfs::{
    Consts, backward_error, fa, finish_ferr, scale_by_bounds, update_bounds,
};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::options::{Diag, Trans, Uplo};

macro_rules! trrfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32,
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
            trrfs(
                false, uplo, trans, diag, n, nrhs, a.get_data(), lda, b.get_data(), ldb, x.get_data(), ldx,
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

trrfs_real!(
    /// Real Single Precision implementation of trrfs
    strrfs,
    f32,
    slacn2
);
trrfs_real!(
    /// Real Double Precision implementation of trrfs
    dtrrfs,
    f64,
    dlacn2
);

macro_rules! trrfs_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, nrhs: i32, a: &FortranArray<Complex<$r>>, lda: i32,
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
            trrfs(
                true, uplo, trans, diag, n, nrhs, a.get_data(), lda, b.get_data(), ldb, x.get_data(), ldx,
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

trrfs_complex!(
    /// Complex Single Precision implementation of trrfs
    ctrrfs,
    f32,
    clacn2
);
trrfs_complex!(
    /// Complex Double Precision implementation of trrfs
    ztrrfs,
    f64,
    zlacn2
);

fn trrfs<T, L>(
    complex: bool,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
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
    } else if nrhs < 0 {
        return bad(5, "NRHS must be non-negative");
    } else if lda < 1.max(n) {
        return bad(7, "LDA must be at least max(1, N)");
    } else if ldb < 1.max(n) {
        return bad(9, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(11, "LDX must be at least max(1, N)");
    }
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let (nu, rh, ld, ldbu, ldxu) = (
        n as usize,
        nrhs as usize,
        lda as usize,
        ldb as usize,
        ldx as usize,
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
    let c = Consts::new(nu, <T::Real as Ops>::eps(), <T::Real as Ops>::safe_min());
    let mone = T::one().scale_real(-one);
    let am = block(a, 0, ld, nu, nu);
    let at = |i: usize, k: usize| a[i + k * ld].abs1();
    for j in 0..rh {
        let xo = j * ldxu;
        let bo = j * ldbu;
        // res := op(A)*x - b
        {
            let mut rv = vector(&x[xo..xo + nu]);
            let _ = trmv(uplo, trans, diag, n, &am, n.max(1), &mut rv, 1);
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
                    for i in 0..end {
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
                    for i in start..nu {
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
                    for i in 0..=k {
                        s = s + at(i, k) * x[xo + i].abs1();
                    }
                } else {
                    s = x[xo + k].abs1();
                    for i in 0..k {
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
                    for i in k..nu {
                        s = s + at(i, k) * x[xo + i].abs1();
                    }
                } else {
                    s = x[xo + k].abs1();
                    for i in (k + 1)..nu {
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
                let _ = trsv(uplo, t, diag, n, &am, n.max(1), &mut rv, 1);
                res.copy_from_slice(&rv.get_data()[..nu]);
                scale_by_bounds(res, bnd);
            } else {
                scale_by_bounds(res, bnd);
                let mut rv = fa(res);
                let _ = trsv(uplo, t, diag, n, &am, n.max(1), &mut rv, 1);
                res.copy_from_slice(&rv.get_data()[..nu]);
            }
        }
        finish_ferr(&x[xo..xo + nu], &mut ferr[j]);
    }
    Ok(())
}
