//! Improves the solution of a positive definite tridiagonal system and
//! provides error bounds (`sptrfs`, `dptrfs`, `cptrfs`, `zptrfs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ptrfs` refines the solution of `A·X = B` computed from the
//! factorization of [`crate::pttrf`] and returns componentwise backward
//! error `berr` and estimated forward error `ferr` bounds.
//!
//! # Arguments
//! - `uplo` (complex only): The form of the factorization.
//! - `n`, `nrhs`, `d`, `e`: The system; `df`, `ef`: its factors.
//! - `b`, `ldb`, `x`, `ldx`: The right hand sides and the solution (improved
//!   on exit).
//! - `ferr`, `berr`: `[out]` the bounds.
//! - `work`: `2n` (real) / `n` (complex); `rwork` (`n`, complex only).
//!
//! # Errors
//! Validates `n`, `nrhs`, `ldb`, `ldx` (real: 1, 2, 8, 10; complex: 2, 3, 9,
//! 11).

#![allow(
    clippy::branches_sharing_code,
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

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::helpers::rfs::{Consts, backward_error, update_bounds};
use crate::options::Uplo;
use crate::pttrf::PtElem;
use crate::pttrs::pttrs;

macro_rules! ptrfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, nrhs: i32, d: &FortranArray<$t>, e: &FortranArray<$t>, df: &FortranArray<$t>,
            ef: &FortranArray<$t>, b: &FortranArray<$t>, ldb: i32, x: &mut FortranArray<$t>, ldx: i32,
            ferr: &mut FortranArray<$t>, berr: &mut FortranArray<$t>, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let nu = n.max(0) as usize;
            let mut bnd = work.get_data()[..nu].to_vec();
            let mut res = work.get_data()[nu..2 * nu].to_vec();
            ptrfs::<$t>(
                false, Uplo::Lower, 1, n, nrhs, d.get_data(), e.get_data(), df.get_data(), ef.get_data(), b.get_data(),
                ldb, x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut bnd,
            )?;
            work.get_data_mut()[..nu].copy_from_slice(&bnd);
            work.get_data_mut()[nu..2 * nu].copy_from_slice(&res);
            Ok(())
        }
    };
}

ptrfs_real!(
    /// Real Single Precision implementation of ptrfs
    sptrfs,
    f32
);
ptrfs_real!(
    /// Real Double Precision implementation of ptrfs
    dptrfs,
    f64
);

macro_rules! ptrfs_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, d: &FortranArray<$r>, e: &FortranArray<Complex<$r>>,
            df: &FortranArray<$r>, ef: &FortranArray<Complex<$r>>, b: &FortranArray<Complex<$r>>, ldb: i32,
            x: &mut FortranArray<Complex<$r>>, ldx: i32, ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            let nu = n.max(0) as usize;
            let mut res = work.get_data()[..nu].to_vec();
            let mut bnd = rwork.get_data()[..nu].to_vec();
            ptrfs::<Complex<$r>>(
                true, uplo, 2, n, nrhs, d.get_data(), e.get_data(), df.get_data(), ef.get_data(), b.get_data(), ldb,
                x.get_data_mut(), ldx, ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut bnd,
            )?;
            work.get_data_mut()[..nu].copy_from_slice(&res);
            rwork.get_data_mut()[..nu].copy_from_slice(&bnd);
            Ok(())
        }
    };
}

ptrfs_complex!(
    /// Complex Single Precision implementation of ptrfs
    cptrfs,
    f32
);
ptrfs_complex!(
    /// Complex Double Precision implementation of ptrfs
    zptrfs,
    f64
);

/// The refinement kernel (`pos` is the argument position of `N`).
fn ptrfs<T>(
    complex: bool,
    uplo: Uplo,
    pos: i32,
    n: i32,
    nrhs: i32,
    d: &[T::Real],
    e: &[T],
    df: &[T::Real],
    ef: &[T],
    b: &[T],
    ldb: i32,
    x: &mut [T],
    ldx: i32,
    ferr: &mut [T::Real],
    berr: &mut [T::Real],
    res: &mut Vec<T>,
    bnd: &mut Vec<T::Real>,
) -> Result<()>
where
    T: PtElem,
    T::Real: Ops,
{
    let bad = |p, reason| Err(LapackError::invalid_argument(p, reason));
    if n < 0 {
        return bad(pos, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(pos + 1, "NRHS must be non-negative");
    } else if ldb < 1.max(n) {
        return bad(
            pos + 6 + i32::from(complex),
            "LDB must be at least max(1, N)",
        );
    } else if ldx < 1.max(n) {
        return bad(
            pos + 8 + i32::from(complex),
            "LDX must be at least max(1, N)",
        );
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
    let upper = complex && uplo == Uplo::Upper;
    // conjugation of the sub- and super-diagonal terms
    let cx_conj = |z: T| if upper { z.conjugate() } else { z };
    let ex_conj = |z: T| if complex && !upper { z.conjugate() } else { z };
    let term = |a: T, xv: T| a.abs1() * xv.abs1();
    let idamax = |w: &[T::Real]| {
        let mut ix = 0;
        let mut dmax = w[0].abs1();
        for i in 1..w.len() {
            if w[i].abs1() > dmax {
                ix = i;
                dmax = w[i].abs1();
            }
        }
        ix
    };
    for j in 0..rh {
        let xo = j * ldxu;
        let bo = j * ldbu;
        let mut count = 1;
        let mut lstres = three;
        loop {
            let xs = &x[xo..xo + nu];
            if nu == 1 {
                let bi = b[bo];
                let dx = T::from_real(d[0]) * xs[0];
                res[0] = bi - dx;
                bnd[0] = bi.abs1() + dx.abs1();
            } else {
                let bi = b[bo];
                let dx = T::from_real(d[0]) * xs[0];
                let ex = ex_conj(e[0]) * xs[1];
                res[0] = bi - dx - ex;
                bnd[0] = bi.abs1() + dx.abs1() + term(e[0], xs[1]);
                for i in 1..nu - 1 {
                    let bi = b[bo + i];
                    let cx = cx_conj(e[i - 1]) * xs[i - 1];
                    let dx = T::from_real(d[i]) * xs[i];
                    let ex = ex_conj(e[i]) * xs[i + 1];
                    res[i] = bi - cx - dx - ex;
                    bnd[i] =
                        bi.abs1() + term(e[i - 1], xs[i - 1]) + dx.abs1() + term(e[i], xs[i + 1]);
                }
                let bi = b[bo + nu - 1];
                let cx = cx_conj(e[nu - 2]) * xs[nu - 2];
                let dx = T::from_real(d[nu - 1]) * xs[nu - 1];
                res[nu - 1] = bi - cx - dx;
                bnd[nu - 1] = bi.abs1() + term(e[nu - 2], xs[nu - 2]) + dx.abs1();
            }
            let s = backward_error(res, bnd, &c);
            berr[j] = s;
            if berr[j] > c.eps && two * berr[j] <= lstres && count <= 5 {
                pttrs::<T>(complex, uplo, "PTRFS", n, 1, df, ef, res, n);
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
        let ix = idamax(bnd);
        ferr[j] = bnd[ix];
        bnd[0] = one;
        for i in 1..nu {
            bnd[i] = one + bnd[i - 1] * ef[i - 1].modulus();
        }
        bnd[nu - 1] = bnd[nu - 1] / df[nu - 1];
        for i in (0..nu - 1).rev() {
            bnd[i] = bnd[i] / df[i] + bnd[i + 1] * ef[i].modulus();
        }
        let ix = idamax(bnd);
        ferr[j] = ferr[j] * bnd[ix].abs1();
        let mut lstres = zero;
        for i in 0..nu {
            let m = x[xo + i].modulus();
            if m > lstres {
                lstres = m;
            }
        }
        if lstres != zero {
            ferr[j] = ferr[j] / lstres;
        }
    }
    Ok(())
}
