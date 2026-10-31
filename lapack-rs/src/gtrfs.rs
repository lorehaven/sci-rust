//! Improves the solution of a general tridiagonal system and provides error
//! bounds (`sgtrfs`, `dgtrfs`, `cgtrfs`, `zgtrfs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gtrfs` refines the solution of `A·X = B` (or the transposed systems)
//! computed from the factorization of [`crate::gttrf`] and returns
//! componentwise backward error `berr` and estimated forward error `ferr`
//! bounds for each right hand side.
//!
//! # Arguments
//! - `trans`, `n`, `nrhs`: The system.
//! - `dl`, `d`, `du`: The original matrix; `dlf`, `df`, `duf`, `du2`, `ipiv`:
//!   its LU factors.
//! - `b`, `ldb`: The right hand sides; `x`, `ldx`: `[in,out]` the solution.
//! - `ferr`, `berr`: `[out]` the bounds.
//! - `work` (`3n` real / `2n` complex) and `iwork` (`n`, real) / `rwork` (`n`,
//!   complex).
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `ldb` (13) and `ldx` (15).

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
use crate::gttrs::{gtts2, itrans};
use crate::helpers::jacobi::Ops;
use crate::helpers::rfs::{
    Consts, backward_error, fa, finish_ferr, scale_by_bounds, update_bounds,
};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::options::Trans;

macro_rules! gtrfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, nrhs: i32, dl: &FortranArray<$t>, d: &FortranArray<$t>, du: &FortranArray<$t>,
            dlf: &FortranArray<$t>, df: &FortranArray<$t>, duf: &FortranArray<$t>, du2: &FortranArray<$t>,
            ipiv: &FortranArray<i32>, b: &FortranArray<$t>, ldb: i32, x: &mut FortranArray<$t>, ldx: i32,
            ferr: &mut FortranArray<$t>, berr: &mut FortranArray<$t>, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<()> {
            let nu = n.max(0) as usize;
            let (mut res, mut v, mut bnd, mut isgn) = (vec![0.0 as $t; nu], vec![0.0 as $t; nu], vec![0.0 as $t; nu], iwork.get_data()[..nu].to_vec());
            let wd = work.get_data();
            if nu > 0 {
                bnd.copy_from_slice(&wd[..nu]);
                res.copy_from_slice(&wd[nu..2 * nu]);
                v.copy_from_slice(&wd[2 * nu..3 * nu]);
            }
            gtrfs(
                false, trans, n, nrhs, [dl.get_data(), d.get_data(), du.get_data()],
                [dlf.get_data(), df.get_data(), duf.get_data(), du2.get_data()], ipiv.get_data(),
                b.get_data(), ldb, x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res,
                &mut v, &mut bnd, |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    let mut ia = FortranArray::new(&isgn[..], &[isgn.len().max(1)]);
                    $lacn2(v.len() as i32, &mut va, &mut xa, &mut ia, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..v.len()]);
                    x.copy_from_slice(&xa.get_data()[..x.len()]);
                    let m = isgn.len();
                    isgn.copy_from_slice(&ia.get_data()[..m]);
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

gtrfs_real!(
    /// Real Single Precision implementation of gtrfs
    sgtrfs,
    f32,
    slacn2
);
gtrfs_real!(
    /// Real Double Precision implementation of gtrfs
    dgtrfs,
    f64,
    dlacn2
);

macro_rules! gtrfs_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, nrhs: i32, dl: &FortranArray<Complex<$r>>, d: &FortranArray<Complex<$r>>,
            du: &FortranArray<Complex<$r>>, dlf: &FortranArray<Complex<$r>>, df: &FortranArray<Complex<$r>>,
            duf: &FortranArray<Complex<$r>>, du2: &FortranArray<Complex<$r>>, ipiv: &FortranArray<i32>,
            b: &FortranArray<Complex<$r>>, ldb: i32, x: &mut FortranArray<Complex<$r>>, ldx: i32,
            ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            let nu = n.max(0) as usize;
            let z = Complex::new(0.0 as $r, 0.0 as $r);
            let (mut res, mut v, mut bnd) = (vec![z; nu], vec![z; nu], vec![0.0 as $r; nu]);
            if nu > 0 {
                res.copy_from_slice(&work.get_data()[..nu]);
                v.copy_from_slice(&work.get_data()[nu..2 * nu]);
                bnd.copy_from_slice(&rwork.get_data()[..nu]);
            }
            gtrfs(
                true, trans, n, nrhs, [dl.get_data(), d.get_data(), du.get_data()],
                [dlf.get_data(), df.get_data(), duf.get_data(), du2.get_data()], ipiv.get_data(),
                b.get_data(), ldb, x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res,
                &mut v, &mut bnd, |v, x, est, kase, isave| {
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

gtrfs_complex!(
    /// Complex Single Precision implementation of gtrfs
    cgtrfs,
    f32,
    clacn2
);
gtrfs_complex!(
    /// Complex Double Precision implementation of gtrfs
    zgtrfs,
    f64,
    zlacn2
);

/// `res := res - op(A)·x` for the tridiagonal `A = (dl, d, du)` (the
/// reference's `LAGTM` with `ALPHA = -1`, `BETA = 1`); `it` is the `ITRANS`
/// code.
fn lagtm_sub<T: Scalar + Number>(it: i32, [dl, d, du]: [&[T]; 3], x: &[T], res: &mut [T]) {
    let n = res.len();
    let cj = |z: T| if it == 2 { z.conjugate() } else { z };
    // the sub/super diagonal roles swap under transposition
    let (lo, up) = if it == 0 { (dl, du) } else { (du, dl) };
    if n == 1 {
        res[0] = res[0] - cj(d[0]) * x[0];
    } else {
        res[0] = res[0] - cj(d[0]) * x[0] - cj(up[0]) * x[1];
        res[n - 1] = res[n - 1] - cj(lo[n - 2]) * x[n - 2] - cj(d[n - 1]) * x[n - 1];
        for i in 1..n - 1 {
            res[i] = res[i] - cj(lo[i - 1]) * x[i - 1] - cj(d[i]) * x[i] - cj(up[i]) * x[i + 1];
        }
    }
}

/// The refinement kernel; `res`, `v`, `bnd` are the residual, the `lacn2`
/// work vector and the bound vector (in the reference's work arrays).
fn gtrfs<T, L>(
    complex: bool,
    trans: Trans,
    n: i32,
    nrhs: i32,
    [dl, d, du]: [&[T]; 3],
    [dlf, df, duf, du2]: [&[T]; 4],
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
    mut lacn2: L,
) -> Result<()>
where
    T: Scalar + Number,
    T::Real: Ops,
    L: FnMut(&mut [T], &mut [T], &mut T::Real, &mut i32, &mut [i32; 3]),
{
    let notran = trans == Trans::NoTranspose;
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {
        return bad(2, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(3, "NRHS must be non-negative");
    } else if ldb < 1.max(n) {
        return bad(13, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(15, "LDX must be at least max(1, N)");
    }
    let zero = <T::Real as num_core::Zero>::zero();
    let one = <T::Real as num_core::One>::one();
    let (nu, rh, ldbu, ldxu) = (n as usize, nrhs as usize, ldb as usize, ldx as usize);
    if nu == 0 || rh == 0 {
        for j in 0..rh {
            ferr[j] = zero;
            berr[j] = zero;
        }
        return Ok(());
    }
    let it_main = itrans(trans, complex);
    // ITRANS of TRANST / TRANSN
    let (it_t, it_n) = match (complex, notran) {
        (true, true) => (2, 0),
        (true, false) => (0, 2),
        (false, true) => (1, 0),
        (false, false) => (0, 1),
    };
    let two = one + one;
    let three = two + one;
    let four = two + two;
    let eps = <T::Real as Ops>::eps();
    let safe1 = four * <T::Real as Ops>::safe_min();
    let c = Consts {
        eps,
        safe1,
        safe2: safe1 / eps,
        nz: four,
    };
    for j in 0..rh {
        let xo = j * ldxu;
        let bo = j * ldbu;
        let mut count = 1;
        let mut lstres = three;
        loop {
            res.copy_from_slice(&b[bo..bo + nu]);
            lagtm_sub(it_main, [dl, d, du], &x[xo..xo + nu], res);
            let cj = |z: T| if it_main == 2 { z.conjugate() } else { z };
            let _ = cj;
            let (lo, up) = if notran { (dl, du) } else { (du, dl) };
            let xs = &x[xo..xo + nu];
            let term = |a: T, xv: T| a.abs1() * xv.abs1();
            if nu == 1 {
                bnd[0] = b[bo].abs1() + term(d[0], xs[0]);
            } else {
                bnd[0] = b[bo].abs1() + term(d[0], xs[0]) + term(up[0], xs[1]);
                for i in 1..nu - 1 {
                    bnd[i] = b[bo + i].abs1()
                        + term(lo[i - 1], xs[i - 1])
                        + term(d[i], xs[i])
                        + term(up[i], xs[i + 1]);
                }
                bnd[nu - 1] = b[bo + nu - 1].abs1()
                    + term(lo[nu - 2], xs[nu - 2])
                    + term(d[nu - 1], xs[nu - 1]);
            }
            let s = backward_error(res, bnd, &c);
            berr[j] = s;
            if berr[j] > c.eps && two * berr[j] <= lstres && count <= 5 {
                gtts2(it_main, nu, 1, dlf, df, duf, du2, ipiv, res, nu);
                for i in 0..nu {
                    x[xo + i] = x[xo + i] + res[i];
                }
                lstres = berr[j];
                count += 1;
                continue;
            }
            break;
        }
        update_bounds(res, bnd, &c);
        let mut kase = 0;
        let mut isave = [0i32; 3];
        loop {
            lacn2(v, res, &mut ferr[j], &mut kase, &mut isave);
            if kase == 0 {
                break;
            }
            if kase == 1 {
                gtts2(it_t, nu, 1, dlf, df, duf, du2, ipiv, res, nu);
                scale_by_bounds(res, bnd);
            } else {
                scale_by_bounds(res, bnd);
                gtts2(it_n, nu, 1, dlf, df, duf, du2, ipiv, res, nu);
            }
        }
        finish_ferr(&x[xo..xo + nu], &mut ferr[j]);
    }
    Ok(())
}
