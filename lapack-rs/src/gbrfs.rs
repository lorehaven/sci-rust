//! Refinement and error bounds for general band systems (`gbrfs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbrfs` refines the solution of `A·X = B` (or the transposed systems)
//! computed from the factorization of [`crate::gbtrf`] and returns
//! componentwise backward error `berr` and forward error `ferr` bounds.
//!
//! # Arguments
//! - `trans`, `n`, `kl`, `ku`, `nrhs`: The system.
//! - `ab`, `ldab`: The original band matrix; `afb`, `ldafb`, `ipiv`: its
//!   LU factors.
//! - `b`, `ldb`, `x`, `ldx`: The right hand sides and the solution (improved
//!   on exit).
//! - `ferr`, `berr`: `[out]` the bounds.
//! - `work` (`3n` real / `2n` complex), `iwork` (`n`, real) / `rwork` (`n`,
//!   complex).
//!
//! # Errors
//! Validates `n` (2), `kl` (3), `ku` (4), `nrhs` (5), `ldab` (7), `ldafb` (9),
//! `ldb` (12) and `ldx` (14).

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gbmv::gbmv;
use crate::error::{LapackError, Result};
use crate::gbtrs::gbtrs;
use crate::helpers::jacobi::Ops;
use crate::helpers::rfs::{
    Consts, backward_error, fa, finish_ferr, scale_by_bounds, update_bounds,
};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::options::Trans;

macro_rules! gbrfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, kl: i32, ku: i32, nrhs: i32, ab: &FortranArray<$t>, ldab: i32,
            afb: &FortranArray<$t>, ldafb: i32, ipiv: &FortranArray<i32>, b: &FortranArray<$t>, ldb: i32,
            x: &mut FortranArray<$t>, ldx: i32, ferr: &mut FortranArray<$t>, berr: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<()> {
            let nu = n.max(0) as usize;
            let wd = work.get_data();
            let (mut bnd, mut res, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec(), wd[2 * nu..3 * nu].to_vec());
            let mut isgn = iwork.get_data()[..nu].to_vec();
            gbrfs(
                false, trans, n, kl, ku, nrhs, ab, ldab, afb.get_data(), ldafb, ipiv.get_data(), b.get_data(), ldb,
                x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd,
                |v, x, est, kase, isave| {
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
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&bnd);
            wm[nu..2 * nu].copy_from_slice(&res);
            wm[2 * nu..3 * nu].copy_from_slice(&v);
            iwork.get_data_mut()[..nu].copy_from_slice(&isgn);
            Ok(())
        }
    };
}

gbrfs_real!(
    /// Real Single Precision implementation of gbrfs
    sgbrfs,
    f32,
    slacn2
);
gbrfs_real!(
    /// Real Double Precision implementation of gbrfs
    dgbrfs,
    f64,
    dlacn2
);

macro_rules! gbrfs_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, kl: i32, ku: i32, nrhs: i32, ab: &FortranArray<Complex<$r>>, ldab: i32,
            afb: &FortranArray<Complex<$r>>, ldafb: i32, ipiv: &FortranArray<i32>,
            b: &FortranArray<Complex<$r>>, ldb: i32, x: &mut FortranArray<Complex<$r>>, ldx: i32,
            ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            let nu = n.max(0) as usize;
            let wd = work.get_data();
            let (mut res, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec());
            let mut bnd = rwork.get_data()[..nu].to_vec();
            gbrfs(
                true, trans, n, kl, ku, nrhs, ab, ldab, afb.get_data(), ldafb, ipiv.get_data(), b.get_data(), ldb,
                x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd,
                |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    $lacn2(v.len() as i32, &mut va, &mut xa, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..v.len()]);
                    x.copy_from_slice(&xa.get_data()[..x.len()]);
                },
            )?;
            work.get_data_mut()[..nu].copy_from_slice(&res);
            work.get_data_mut()[nu..2 * nu].copy_from_slice(&v);
            rwork.get_data_mut()[..nu].copy_from_slice(&bnd);
            Ok(())
        }
    };
}

gbrfs_complex!(
    /// Complex Single Precision implementation of gbrfs
    cgbrfs,
    f32,
    clacn2
);
gbrfs_complex!(
    /// Complex Double Precision implementation of gbrfs
    zgbrfs,
    f64,
    zlacn2
);

fn gbrfs<T, L>(
    complex: bool,
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab_fa: &FortranArray<T>,
    ldab: i32,
    afb: &[T],
    ldafb: i32,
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
    } else if kl < 0 {
        return bad(3, "KL must be non-negative");
    } else if ku < 0 {
        return bad(4, "KU must be non-negative");
    } else if nrhs < 0 {
        return bad(5, "NRHS must be non-negative");
    } else if ldab < kl + ku + 1 {
        return bad(7, "LDAB must be at least KL + KU + 1");
    } else if ldafb < 2 * kl + ku + 1 {
        return bad(9, "LDAFB must be at least 2*KL + KU + 1");
    } else if ldb < 1.max(n) {
        return bad(12, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(14, "LDX must be at least max(1, N)");
    }
    let zero = <T::Real as num_core::Zero>::zero();
    let one = <T::Real as num_core::One>::one();
    let (nu, rh, ldbu, ldxu, ldabu) = (
        n as usize,
        nrhs as usize,
        ldb as usize,
        ldx as usize,
        ldab as usize,
    );
    let (klu, kuu) = (kl as usize, ku as usize);
    if nu == 0 || rh == 0 {
        for j in 0..rh {
            ferr[j] = zero;
            berr[j] = zero;
        }
        return Ok(());
    }
    // TRANST / TRANSN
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
    let two = one + one;
    let three = two + one;
    let nzu = (klu + kuu + 2).min(nu + 1);
    let mut nz = zero;
    for _ in 0..nzu {
        nz = nz + one;
    }
    let eps = <T::Real as Ops>::eps();
    let safe1 = nz * <T::Real as Ops>::safe_min();
    let c = Consts {
        eps,
        safe1,
        safe2: safe1 / eps,
        nz,
    };
    let abd = ab_fa.get_data();
    let mone = T::one().scale_real(-one);
    for j in 0..rh {
        let xo = j * ldxu;
        let bo = j * ldbu;
        let mut count = 1;
        let mut lstres = three;
        loop {
            res.copy_from_slice(&b[bo..bo + nu]);
            {
                let xv = FortranArray::new(&x[xo..xo + nu], &[nu]);
                let mut rv = fa(res);
                let _ = gbmv(
                    trans,
                    n,
                    n,
                    kl,
                    ku,
                    mone,
                    ab_fa,
                    ldab,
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
                for k in 1..=nu {
                    let xk = x[xo + k - 1].abs1();
                    // KK + I = KU + 1 - K + I
                    for i in 1.max(k.saturating_sub(kuu))..=nu.min(k + klu) {
                        bnd[i - 1] = bnd[i - 1] + abd[(kuu + i - k) + (k - 1) * ldabu].abs1() * xk;
                    }
                }
            } else {
                for k in 1..=nu {
                    let mut s = zero;
                    for i in 1.max(k.saturating_sub(kuu))..=nu.min(k + klu) {
                        s = s + abd[(kuu + i - k) + (k - 1) * ldabu].abs1() * x[xo + i - 1].abs1();
                    }
                    bnd[k - 1] = bnd[k - 1] + s;
                }
            }
            let s = backward_error(res, bnd, &c);
            berr[j] = s;
            if berr[j] > c.eps && two * berr[j] <= lstres && count <= 5 {
                gbtrs(complex, trans, n, kl, ku, 1, afb, ldafb, ipiv, res, n);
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
                gbtrs(complex, transt, n, kl, ku, 1, afb, ldafb, ipiv, res, n);
                scale_by_bounds(res, bnd);
            } else {
                scale_by_bounds(res, bnd);
                gbtrs(complex, transn, n, kl, ku, 1, afb, ldafb, ipiv, res, n);
            }
        }
        finish_ferr(&x[xo..xo + nu], &mut ferr[j]);
    }
    Ok(())
}
