//! Improves the computed solution of a general linear system and provides
//! error bounds (`sgerfs`, `dgerfs`, `cgerfs`, `zgerfs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gerfs` refines the solution of `A·X = B` (or the transposed systems)
//! computed from the factorization `A = P·L·U`, and returns componentwise
//! backward error `berr` and estimated forward error `ferr` bounds for each
//! right hand side.
//!
//! # Arguments
//! - `trans`, `n`, `nrhs`: The system.
//! - `a`, `lda`: The original matrix; `af`, `ldaf`, `ipiv`: its LU factors.
//! - `b`, `ldb`: The right hand sides; `x`, `ldx`: `[in,out]` the solution,
//!   improved on exit.
//! - `ferr`, `berr`: `[out]` the bounds.
//! - `work` (`3n` real / `2n` complex) and `iwork` (`n`, real) / `rwork` (`n`,
//!   complex).
//!
//! # Errors
//! Validates `trans` (1, complex rejects nothing), `n` (2), `nrhs` (3), `lda`
//! (5), `ldaf` (7), `ldb` (10) and `ldx` (12).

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

use crate::error::{LapackError, Result};
use crate::getrs::getrs;
use crate::helpers::blocks::{block, vector};
use crate::helpers::jacobi::Ops;
use crate::helpers::rfs::{
    Consts, backward_error, fa, finish_ferr, scale_by_bounds, update_bounds,
};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::options::Trans;

type Lacn2<T> = fn(
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
    &mut FortranArray<i32>,
    &mut <T as Scalar>::Real,
    &mut i32,
    &mut [i32; 3],
);

fn lacn2_sd<T: Scalar + Number>(
    f: fn(
        i32,
        &mut FortranArray<T>,
        &mut FortranArray<T>,
        &mut FortranArray<i32>,
        &mut T::Real,
        &mut i32,
        &mut [i32; 3],
    ),
) -> Lacn2<T> {
    f
}

macro_rules! gerfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32, af: &FortranArray<$t>, ldaf: i32,
            ipiv: &FortranArray<i32>, b: &FortranArray<$t>, ldb: i32, x: &mut FortranArray<$t>, ldx: i32,
            ferr: &mut FortranArray<$t>, berr: &mut FortranArray<$t>, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<()> {
            let _ = lacn2_sd::<$t>($lacn2);
            let nu = n as usize;
            let (mut res, mut v, mut bnd, mut isgn) = (vec![0.0 as $t; nu], vec![0.0 as $t; nu], vec![0.0 as $t; nu], iwork.get_data()[..nu.max(0)].to_vec());
            let wd = work.get_data();
            if nu > 0 {
                bnd.copy_from_slice(&wd[..nu]);
                res.copy_from_slice(&wd[nu..2 * nu]);
                v.copy_from_slice(&wd[2 * nu..3 * nu]);
            }
            gerfs(
                false, trans, n, nrhs, a.get_data(), lda, af.get_data(), ldaf, ipiv.get_data(), b.get_data(), ldb,
                x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd,
                &mut isgn, |v, x, est, kase, isave, isgn| {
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

gerfs_real!(
    /// Real Single Precision implementation of gerfs
    sgerfs,
    f32,
    slacn2
);
gerfs_real!(
    /// Real Double Precision implementation of gerfs
    dgerfs,
    f64,
    dlacn2
);

macro_rules! gerfs_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, nrhs: i32, a: &FortranArray<Complex<$r>>, lda: i32,
            af: &FortranArray<Complex<$r>>, ldaf: i32, ipiv: &FortranArray<i32>, b: &FortranArray<Complex<$r>>,
            ldb: i32, x: &mut FortranArray<Complex<$r>>, ldx: i32, ferr: &mut FortranArray<$r>,
            berr: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            let nu = n as usize;
            let z = Complex::new(0.0 as $r, 0.0 as $r);
            let (mut res, mut v, mut bnd, mut isgn) = (vec![z; nu], vec![z; nu], vec![0.0 as $r; nu], Vec::<i32>::new());
            if nu > 0 {
                res.copy_from_slice(&work.get_data()[..nu]);
                v.copy_from_slice(&work.get_data()[nu..2 * nu]);
                bnd.copy_from_slice(&rwork.get_data()[..nu]);
            }
            gerfs(
                true, trans, n, nrhs, a.get_data(), lda, af.get_data(), ldaf, ipiv.get_data(), b.get_data(), ldb,
                x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd,
                &mut isgn, |v, x, est, kase, isave, _isgn| {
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

gerfs_complex!(
    /// Complex Single Precision implementation of gerfs
    cgerfs,
    f32,
    clacn2
);
gerfs_complex!(
    /// Complex Double Precision implementation of gerfs
    zgerfs,
    f64,
    zlacn2
);

/// The refinement kernel; `res`, `v`, `bnd` are the residual, the `lacn2`
/// work vector and the bound vector (in the reference's work arrays).
fn gerfs<T, L>(
    complex: bool,
    trans: Trans,
    n: i32,
    nrhs: i32,
    a: &[T],
    lda: i32,
    af: &[T],
    ldaf: i32,
    ipiv: &[i32],
    b: &[T],
    ldb: i32,
    x: &mut [T],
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
    let notran = trans == Trans::NoTranspose;
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {
        return bad(2, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(3, "NRHS must be non-negative");
    } else if lda < 1.max(n) {
        return bad(5, "LDA must be at least max(1, N)");
    } else if ldaf < 1.max(n) {
        return bad(7, "LDAF must be at least max(1, N)");
    } else if ldb < 1.max(n) {
        return bad(10, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(12, "LDX must be at least max(1, N)");
    }
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let (nu, rh, ld, ldfu, ldbu, ldxu) = (
        n as usize,
        nrhs as usize,
        lda as usize,
        ldaf as usize,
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
    // TRANST / TRANSN as in the reference.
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
    let three = one + one + one;
    let two = one + one;
    let mone = T::one().scale_real(-one);
    let am = block(a, 0, ld, nu, nu);
    for j in 0..rh {
        let xo = j * ldxu;
        let bo = j * ldbu;
        let mut count = 1;
        let mut lstres = three;
        loop {
            // res := b - op(A)*x
            res.copy_from_slice(&b[bo..bo + nu]);
            {
                let xv = vector(&x[xo..xo + nu]);
                let mut rv = fa(res);
                let _ = crate::blas::gemv::gemv(
                    trans,
                    n,
                    n,
                    mone,
                    &am,
                    n.max(1),
                    &xv,
                    1,
                    T::one(),
                    &mut rv,
                    1,
                );
                res.copy_from_slice(&rv.get_data()[..nu]);
            }
            for i in 0..nu {
                bnd[i] = b[bo + i].abs1();
            }
            if notran {
                for k in 0..nu {
                    let xk = x[xo + k].abs1();
                    for i in 0..nu {
                        bnd[i] = bnd[i] + a[i + k * ld].abs1() * xk;
                    }
                }
            } else {
                for k in 0..nu {
                    let mut s = zero;
                    for i in 0..nu {
                        s = s + a[i + k * ld].abs1() * x[xo + i].abs1();
                    }
                    bnd[k] = bnd[k] + s;
                }
            }
            let s = backward_error(res, bnd, &c);
            berr[j] = s;
            if berr[j] > c.eps && two * berr[j] <= lstres && count <= 5 {
                getrs(trans, n, 1, af, ldaf, ipiv, res, n, complex)?;
                for i in 0..nu {
                    x[xo + i] = x[xo + i] + res[i];
                }
                lstres = berr[j];
                count += 1;
                let _ = ldfu;
                continue;
            }
            break;
        }
        update_bounds(res, bnd, &c);
        let mut kase = 0;
        let mut isave = [0i32; 3];
        loop {
            lacn2(v, res, &mut ferr[j], &mut kase, &mut isave, isgn);
            if kase == 0 {
                break;
            }
            if kase == 1 {
                getrs(transt, n, 1, af, ldaf, ipiv, res, n, complex)?;
                scale_by_bounds(res, bnd);
            } else {
                scale_by_bounds(res, bnd);
                getrs(transn, n, 1, af, ldaf, ipiv, res, n, complex)?;
            }
        }
        finish_ferr(&x[xo..xo + nu], &mut ferr[j]);
    }
    Ok(())
}
