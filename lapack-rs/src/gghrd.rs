//! Reduces a matrix pair to generalized upper Hessenberg form (`gghrd`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gghrd` reduces `(A, B)` to `(H, T)` with `H` upper Hessenberg and `T` upper
//! triangular by unitary transformations, optionally accumulating them in
//! `Q` and `Z`.
//!
//! # Arguments
//! - `compq`, `compz`: `NoVectors`, `Update` or `Identity`.
//! - `n`, `ilo`, `ihi`, `a`, `lda`, `b`, `ldb`: The pair; `B` is assumed upper
//!   triangular (it is zeroed below the diagonal on entry).
//! - `q`, `ldq`, `z`, `ldz`: The accumulated left / right transformations.
//!
//! # Errors
//! Validates `compq` (1), `compz` (2), `n` (3), `ilo` (4), `ihi` (5), `lda`
//! (7), `ldb` (9), `ldq` (11) and `ldz` (13).

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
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
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::rot::{crot, drot, srot, zrot};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::helpers::jsv::laset;
use crate::lartg::{clartg, dlartg, slartg, zlartg};
use crate::options::Compz;

type Lartg<T, R> = fn(T, T, &mut R, &mut T, &mut T);
type Rot<T, R> = fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, R, T);

macro_rules! gghrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lartg:expr, $rot:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            compq: Compz, compz: Compz, n: i32, ilo: i32, ihi: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, q: &mut FortranArray<$t>, ldq: i32, z: &mut FortranArray<$t>,
            ldz: i32,
        ) -> Result<()> {
            gghrd::<$t, $r>(compq, compz, n, ilo, ihi, a, lda, b, ldb, q, ldq, z, ldz, $lartg, $rot)
        }
    };
}

fn real_lartg_s(f: f32, g: f32, c: &mut f32, s: &mut f32, r: &mut f32) {
    slartg(f, g, c, s, r);
}
fn real_lartg_d(f: f64, g: f64, c: &mut f64, s: &mut f64, r: &mut f64) {
    dlartg(f, g, c, s, r);
}

gghrd_wrapper!(
    /// Real Single Precision implementation of gghrd
    sgghrd,
    f32,
    f32,
    real_lartg_s,
    srot
);
gghrd_wrapper!(
    /// Real Double Precision implementation of gghrd
    dgghrd,
    f64,
    f64,
    real_lartg_d,
    drot
);
gghrd_wrapper!(
    /// Complex Single Precision implementation of gghrd
    cgghrd,
    Complex<f32>,
    f32,
    clartg,
    crot
);
gghrd_wrapper!(
    /// Complex Double Precision implementation of gghrd
    zgghrd,
    Complex<f64>,
    f64,
    zlartg,
    zrot
);

/// Rotates the strided vectors starting at `x` and `y` (`DROT` / `ZROT`).
fn rotate<T: Scalar<Real = R> + Number, R: RealScalar>(
    d: &mut [T],
    rot: Rot<T, R>,
    len: i32,
    x: usize,
    incx: usize,
    y: usize,
    incy: usize,
    c: R,
    s: T,
) {
    if len <= 0 {
        return;
    }
    let mut xv = vget(d, x, incx, len as usize);
    let mut yv = vget(d, y, incy, len as usize);
    rot(len, &mut xv, 1, &mut yv, 1, c, s);
    vput(d, x, incx, len as usize, &xv);
    vput(d, y, incy, len as usize, &yv);
}

#[allow(clippy::too_many_arguments)]
fn gghrd<T: Scalar<Real = R> + Number, R: RealScalar>(
    compq: Compz,
    compz: Compz,
    n: i32,
    ilo: i32,
    ihi: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    b: &mut FortranArray<T>,
    ldb: i32,
    q: &mut FortranArray<T>,
    ldq: i32,
    z: &mut FortranArray<T>,
    ldz: i32,
    lartg: Lartg<T, R>,
    rot: Rot<T, R>,
) -> Result<()> {
    let ilq = compq != Compz::NoVectors;
    let ilz = compz != Compz::NoVectors;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if n < 0 {
        return bad(3, "N must be non-negative");
    } else if ilo < 1 {
        return bad(4, "ILO must be at least 1");
    } else if ihi > n || ihi < ilo - 1 {
        return bad(5, "IHI must be in ILO-1..=N");
    } else if lda < 1.max(n) {
        return bad(7, "LDA must be at least max(1, N)");
    } else if ldb < 1.max(n) {
        return bad(9, "LDB must be at least max(1, N)");
    } else if (ilq && ldq < n) || ldq < 1 {
        return bad(11, "LDQ is too small");
    } else if (ilz && ldz < n) || ldz < 1 {
        return bad(13, "LDZ is too small");
    }
    let (zero, one) = (T::zero(), T::one());
    let (nu, lda_u, ldb_u, ldq_u, ldz_u) = (
        n as usize,
        lda as usize,
        ldb as usize,
        ldq as usize,
        ldz as usize,
    );
    if compq == Compz::Identity {
        laset('A', nu, nu, zero, one, q.get_data_mut(), 0, ldq_u);
    }
    if compz == Compz::Identity {
        laset('A', nu, nu, zero, one, z.get_data_mut(), 0, ldz_u);
    }
    if n <= 1 {
        return Ok(());
    }
    let ia = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * lda_u;
    let ib = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldb_u;
    let iq = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldq_u;
    let iz = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldz_u;
    let (ad, bd, qd, zd) = (
        a.get_data_mut(),
        b.get_data_mut(),
        q.get_data_mut(),
        z.get_data_mut(),
    );
    for jcol in 1..n {
        for jrow in jcol + 1..=n {
            bd[ib(jrow, jcol)] = zero;
        }
    }
    for jcol in ilo..=ihi - 2 {
        let mut jrow = ihi;
        while jrow >= jcol + 2 {
            // rotate rows jrow-1, jrow to kill A(jrow, jcol)
            let temp = ad[ia(jrow - 1, jcol)];
            let (mut c, mut s, mut r) = (R::zero(), zero, zero);
            lartg(temp, ad[ia(jrow, jcol)], &mut c, &mut s, &mut r);
            ad[ia(jrow - 1, jcol)] = r;
            ad[ia(jrow, jcol)] = zero;
            rotate(
                ad,
                rot,
                n - jcol,
                ia(jrow - 1, jcol + 1),
                lda_u,
                ia(jrow, jcol + 1),
                lda_u,
                c,
                s,
            );
            rotate(
                bd,
                rot,
                n + 2 - jrow,
                ib(jrow - 1, jrow - 1),
                ldb_u,
                ib(jrow, jrow - 1),
                ldb_u,
                c,
                s,
            );
            if ilq {
                rotate(
                    qd,
                    rot,
                    n,
                    iq(1, jrow - 1),
                    1,
                    iq(1, jrow),
                    1,
                    c,
                    s.conjugate(),
                );
            }
            // rotate columns jrow, jrow-1 to kill B(jrow, jrow-1)
            let temp = bd[ib(jrow, jrow)];
            lartg(temp, bd[ib(jrow, jrow - 1)], &mut c, &mut s, &mut r);
            bd[ib(jrow, jrow)] = r;
            bd[ib(jrow, jrow - 1)] = zero;
            rotate(ad, rot, ihi, ia(1, jrow), 1, ia(1, jrow - 1), 1, c, s);
            rotate(bd, rot, jrow - 1, ib(1, jrow), 1, ib(1, jrow - 1), 1, c, s);
            if ilz {
                rotate(zd, rot, n, iz(1, jrow), 1, iz(1, jrow - 1), 1, c, s);
            }
            jrow -= 1;
        }
    }
    Ok(())
}
