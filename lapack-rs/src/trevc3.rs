//! Computes some or all of the right and/or left eigenvectors of an upper
//! (quasi-)triangular matrix, using blocked back-transformation.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trevc3` computes some or all of the right and/or left eigenvectors of a
//! real upper quasi-triangular matrix `T` (or a complex upper triangular
//! one). Matrices of this type are produced by the Schur factorization of a
//! general matrix: `A = Q*T*Qᴴ`, as computed by [`crate::hseqr`].
//!
//! The right eigenvector `x` and the left eigenvector `y` of `T`
//! corresponding to an eigenvalue `w` are defined by `T*x = w*x`,
//! `yᴴ*T = w*yᴴ`. The computed eigenvectors are normalized so that the
//! component of largest magnitude has magnitude 1 (for complex pairs of the
//! real routine: the sum of absolute values of the real and imaginary
//! parts).
//!
//! # Arguments
//! - `side`: [`EigSide::Right`], [`EigSide::Left`] or [`EigSide::Both`].
//! - `howmny`: [`Howmny::All`] (all eigenvectors, stored in `vr`/`vl`),
//!   [`Howmny::Backtransform`] (all, backtransformed by the matrices in
//!   `vr`/`vl` on entry, normally the Schur vectors) or [`Howmny::Selected`]
//!   (those flagged in `select`).
//! - `select` (only for [`Howmny::Selected`]): which eigenvectors to
//!   compute. For the real routine a complex conjugate pair is selected if
//!   either member is, and `select` is updated to flag the first of the pair.
//! - `n`: The order of `T`.
//! - `t`, `ldt`: The (quasi-)triangular matrix.
//! - `vl`, `ldvl`: `[in,out]` left eigenvectors, as columns.
//! - `vr`, `ldvr`: `[in,out]` right eigenvectors, as columns.
//! - `mm`: The number of columns in `vl` and/or `vr` (`>= m`).
//! - `work`: Workspace; its length plays the reference's `LWORK` (at least
//!   `3 * n`; larger enables blocked back-transformation; see
//!   [`dtrevc3_work_size`] and friends).
//!
//! # Errors
//! Validates `side` and `howmny` (not possible), `n` (4), `ldt` (6), `ldvl`
//! (8), `ldvr` (10), `mm` (11) and the length of `work` (12).
//!
//! # Returns
//! The number `m` of columns of `vl`/`vr` actually used. (A complex
//! conjugate pair uses two columns in the real case.)
//!
//! # Note
//! The reference works on slices of its `WORK` array and of `VL`/`VR`; the
//! translation here addresses them through explicit offsets. The BLAS-3/2
//! calls are made on compact copies of the addressed blocks.

#![allow(
    clippy::assign_op_pattern,
    clippy::unnecessary_to_owned,
    clippy::type_complexity,
    clippy::int_plus_one,
    clippy::useless_let_if_seq,
    clippy::branches_sharing_code,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_long_first_doc_paragraph,
    clippy::needless_range_loop,
    clippy::disallowed_names,
    clippy::needless_late_init,
    clippy::items_after_statements,
    clippy::range_minus_one,
    clippy::ignored_unit_patterns,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::unnecessary_wraps,
    clippy::mut_range_bound,
    clippy::suboptimal_flops,
    clippy::float_cmp
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::blas::asum::{dzasum, scasum};
use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::blas::scal::{csscal, zdscal};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{blk, put_block, vget, vput};
use crate::ilaenv::ilaenv;
use crate::lahr2::{Gemm, Gemv};
use crate::laln2::{dlaln2, slaln2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::latrs::{clatrs, zlatrs};
use crate::options::{Diag, EigSide, Howmny, Trans, Uplo};
use num_core::complex::Complex;

type Fa<R> = FortranArray<R>;
type Laln2<R> = fn(
    bool,
    i32,
    i32,
    R,
    R,
    &Fa<R>,
    i32,
    R,
    R,
    &Fa<R>,
    i32,
    R,
    R,
    &mut Fa<R>,
    i32,
    &mut R,
    &mut R,
    &mut i32,
);

/// `DDOT` of two unit-stride runs: the reference's left-to-right accumulation.
fn dot_slices<R: RealScalar>(x: &[R], y: &[R]) -> R {
    let mut t = R::zero();
    for (a, b) in x.iter().zip(y) {
        t = t + *a * *b;
    }
    t
}

type Iamax<R> = fn(i32, &Fa<R>, i32) -> i32;

#[derive(Clone, Copy)]
struct Kit<R: RealScalar> {
    name: &'static str,
    unfl: R,
    ulp: R,
    laln2: Laln2<R>,
    gemv: Gemv<R>,
    gemm: Gemm<R>,
    iamax: Iamax<R>,
}

macro_rules! trevc3_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $r:ty, $nm:literal, $lam:ident, $laln2:ident,
     $gemv:ident, $gemm:ident, $iamax:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: EigSide,
            howmny: Howmny,
            select: &mut [bool],
            n: i32,
            t: &FortranArray<$r>,
            ldt: i32,
            vl: &mut FortranArray<$r>,
            ldvl: i32,
            vr: &mut FortranArray<$r>,
            ldvr: i32,
            mm: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                name: $nm,
                unfl: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                laln2: $laln2,
                gemv: $gemv,
                gemm: $gemm,
                iamax: $iamax,
            };
            trevc3(side, howmny, select, n, t, ldt, vl, ldvl, vr, ldvr, mm, work, &kit)
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(side: EigSide, howmny: Howmny, n: i32) -> i32 {
            maxwrk($nm, side, howmny, n)
        }
    };
}

trevc3_api!(
    /// Real Single Precision implementation of `trevc3`
    strevc3,
    strevc3_work_size,
    f32,
    "STREVC",
    slamch,
    slaln2,
    sgemv,
    sgemm,
    isamax
);
trevc3_api!(
    /// Real Double Precision implementation of `trevc3`
    dtrevc3,
    dtrevc3_work_size,
    f64,
    "DTREVC",
    dlamch,
    dlaln2,
    dgemv,
    dgemm,
    idamax
);

const NBMIN: i32 = 8;
const NBMAX: i32 = 128;

fn maxwrk(name: &str, side: EigSide, howmny: Howmny, n: i32) -> i32 {
    let opts = format!("{}{}", side.to_char(), howmny.to_char());
    let nb = ilaenv(1, name, &opts, n, -1, -1, -1);
    1.max(n + 2 * n * nb)
}

#[allow(
    unused_assignments,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn trevc3<R: RealScalar>(
    side: EigSide,
    howmny: Howmny,
    select: &mut [bool],
    n: i32,
    t: &Fa<R>,
    ldt: i32,
    vl: &mut Fa<R>,
    ldvl: i32,
    vr: &mut Fa<R>,
    ldvr: i32,
    mm: i32,
    work: &mut Fa<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let bothv = side == EigSide::Both;
    let rightv = side == EigSide::Right || bothv;
    let leftv = side == EigSide::Left || bothv;
    let allv = howmny == Howmny::All;
    let over = howmny == Howmny::Backtransform;
    let somev = howmny == Howmny::Selected;
    let _ = allv;
    let lwork = work.get_data().len() as i32;

    // Set the constants to control overflow.
    let mut nb = ilaenv(
        1,
        kit.name,
        &format!("{}{}", side.to_char(), howmny.to_char()),
        n,
        -1,
        -1,
        -1,
    );
    let maxwrk = 1.max(n + 2 * n * nb);
    if lwork >= 1 {
        work.get_data_mut()[0] = R::from(f64::from(maxwrk)).expect("maxwrk");
    }

    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if ldt < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDT must be at least max(1, N)",
        ));
    }
    if ldvl < 1 || (leftv && ldvl < n) {
        return Err(LapackError::invalid_argument(8, "LDVL is too small"));
    }
    if ldvr < 1 || (rightv && ldvr < n) {
        return Err(LapackError::invalid_argument(10, "LDVR is too small"));
    }
    if lwork < 1.max(3 * n) {
        return Err(LapackError::invalid_argument(
            12,
            "WORK must have at least max(1, 3*N) elements",
        ));
    }

    let (ldt_u, ldvl_u, ldvr_u) = (ldt as usize, ldvl as usize, ldvr as usize);
    let td = t.get_data();
    let it = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldt_u;
    let ivl = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldvl_u;
    let ivr = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldvr_u;
    // WORK( K + V*N )
    let wi_ = |k: i32, v: i32| (k + v * n - 1) as usize;

    // Use blocked version of back-transformation if sufficient workspace.
    // Zero-out the workspace to avoid potential NaN propagation.
    let m;
    if somev {
        let mut mm_ = 0;
        let mut pair = false;
        for j in 1..=n {
            if pair {
                pair = false;
                select[(j - 1) as usize] = false;
            } else if j < n {
                if td[it(j + 1, j)] == zero {
                    if select[(j - 1) as usize] {
                        mm_ += 1;
                    }
                } else {
                    pair = true;
                    if select[(j - 1) as usize] || select[j as usize] {
                        select[(j - 1) as usize] = true;
                        mm_ += 2;
                    }
                }
            } else if select[(n - 1) as usize] {
                mm_ += 1;
            }
        }
        m = mm_;
    } else {
        m = n;
    }
    if mm < m {
        return Err(LapackError::invalid_argument(11, "MM is too small"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(m);
    }

    if over && lwork >= n + 2 * n * NBMIN {
        nb = (lwork - n) / (2 * n);
        nb = nb.min(NBMAX);
        let wd = work.get_data_mut();
        for q in 0..(n * (1 + 2 * nb)) as usize {
            wd[q] = zero;
        }
    } else {
        nb = 1;
    }

    // Set the constants to control overflow.
    let unfl = kit.unfl;
    let ulp = kit.ulp;
    let rn = R::from(f64::from(n)).expect("n");
    let smlnum = unfl * (rn / ulp);
    let bignum = (one - ulp) / smlnum;

    // Compute 1-norm of each column of strictly upper triangular part of T
    // to control overflow in triangular solver.
    {
        let wd = work.get_data_mut();
        wd[0] = zero;
        for j in 2..=n {
            wd[(j - 1) as usize] = zero;
            for i in 1..j {
                wd[(j - 1) as usize] = wd[(j - 1) as usize] + td[it(i, j)].abs();
            }
        }
    }

    let mut iscomplex = vec![0_i32; NBMAX as usize + 2];
    let mut x = FortranArray::new(&[zero; 4], &[2, 2]);
    let (mut scale, mut xnorm, mut ierr) = (zero, zero, 0);
    let mut remax = zero;
    let mut emax = zero;

    // `DAXPY( cnt, a, X, 1, Y, 1 )` with x in `t` and y in `work`.
    let axpy_tw = |wd: &mut [R], cnt: i32, a: R, xo: usize, yo: usize| {
        if cnt <= 0 || a == zero {
            return;
        }
        for i in 0..cnt as usize {
            wd[yo + i] = wd[yo + i] + a * td[xo + i];
        }
    };
    let scal_w = |wd: &mut [R], cnt: i32, a: R, o: usize| {
        for i in 0..cnt.max(0) as usize {
            wd[o + i] = a * wd[o + i];
        }
    };

    // Calls `DLALN2` with `A = T(j1.., j1..)` (na x na), `B = WORK(boff)` (na
    // x nw, ld n), writing the solution into `x`.
    let laln2_call = |wd: &[R],
                      x: &mut Fa<R>,
                      ltrans: bool,
                      na: i32,
                      nw: i32,
                      smin: R,
                      ar: i32,
                      ac: i32,
                      boff: usize,
                      wr: R,
                      wi: R,
                      scale: &mut R,
                      xnorm: &mut R,
                      ierr: &mut i32| {
        let (am, ldam) = blk(td, it(ar, ac), ldt_u, na as usize, na as usize);
        let (bm, ldbm) = blk(wd, boff, n as usize, na as usize, nw as usize);
        (kit.laln2)(
            ltrans, na, nw, smin, one, &am, ldam, one, one, &bm, ldbm, wr, wi, x, 2, scale, xnorm,
            ierr,
        );
    };

    if rightv {
        // ============================================================
        // Compute right eigenvectors.
        //
        // IV is index of column in current block. For complex right
        // vector, uses IV-1 for real part and IV for complex part.
        // Non-blocked version always uses IV=2; blocked version starts with
        // IV=NB, goes down to 1 or 2. (Note the "0-th" column is used for
        // 1-norms computed above.)
        let mut iv = 2;
        if nb > 2 {
            iv = nb;
        }
        let mut ip = 0;
        let mut is = m;
        for ki in (1..=n).rev() {
            if ip == -1 {
                // previous iteration (ki+1) was second of conjugate pair, so
                // this ki is first of conjugate pair; skip to end of loop
                ip = 1;
                continue;
            } else if ki == 1 {
                // last column, so this ki must be real eigenvalue
                ip = 0;
            } else if td[it(ki, ki - 1)] == zero {
                // zero on sub-diagonal, so this ki is real eigenvalue
                ip = 0;
            } else {
                // non-zero on sub-diagonal, so this ki is second of
                // conjugate pair
                ip = -1;
            }

            if somev {
                if ip == 0 {
                    if !select[(ki - 1) as usize] {
                        continue;
                    }
                } else if !select[(ki - 2) as usize] {
                    continue;
                }
            }

            // Compute the KI-th eigenvalue (WR,WI).
            let wr = td[it(ki, ki)];
            let mut wi = zero;
            if ip != 0 {
                wi = td[it(ki, ki - 1)].abs().sqrt() * td[it(ki - 1, ki)].abs().sqrt();
            }
            let smin = (ulp * (wr.abs() + wi.abs())).max(smlnum);

            if ip == 0 {
                // --------------------------------------------------------
                // Real right eigenvector
                work.get_data_mut()[wi_(ki, iv)] = one;
                // Form right-hand side.
                for k in 1..ki {
                    work.get_data_mut()[wi_(k, iv)] = -td[it(k, ki)];
                }
                // Solve upper quasi-triangular system:
                // [ T(1:KI-1,1:KI-1) - WR ]*X = SCALE*WORK.
                let mut jnxt = ki - 1;
                for j in (1..ki).rev() {
                    if j > jnxt {
                        continue;
                    }
                    let mut j1 = j;
                    let j2 = j;
                    jnxt = j - 1;
                    if j > 1 && td[it(j, j - 1)] != zero {
                        j1 = j - 1;
                        jnxt = j - 2;
                    }
                    if j1 == j2 {
                        // 1-by-1 diagonal block
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            false,
                            1,
                            1,
                            smin,
                            j,
                            j,
                            wi_(j, iv),
                            wr,
                            zero,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let xd = |r: usize, c: usize| x.get_data()[r + 2 * c];
                        let mut x11 = xd(0, 0);
                        // Scale X(1,1) to avoid overflow when updating the
                        // right-hand side.
                        if xnorm > one && work.get_data()[(j - 1) as usize] > bignum / xnorm {
                            x11 = x11 / xnorm;
                            scale = scale / xnorm;
                        }
                        // Scale if necessary
                        let wd = work.get_data_mut();
                        if scale != one {
                            scal_w(wd, ki, scale, wi_(1, iv));
                        }
                        wd[wi_(j, iv)] = x11;
                        // Update right-hand side
                        axpy_tw(wd, j - 1, -x11, it(1, j), wi_(1, iv));
                    } else {
                        // 2-by-2 diagonal block
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            false,
                            2,
                            1,
                            smin,
                            j - 1,
                            j - 1,
                            wi_(j - 1, iv),
                            wr,
                            zero,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let xd = |r: usize, c: usize| x.get_data()[r + 2 * c];
                        let (mut x11, mut x21) = (xd(0, 0), xd(1, 0));
                        // Scale X(1,1) and X(2,1) to avoid overflow when
                        // updating the right-hand side.
                        if xnorm > one {
                            let beta = work.get_data()[(j - 2) as usize]
                                .max(work.get_data()[(j - 1) as usize]);
                            if beta > bignum / xnorm {
                                x11 = x11 / xnorm;
                                x21 = x21 / xnorm;
                                scale = scale / xnorm;
                            }
                        }
                        let wd = work.get_data_mut();
                        if scale != one {
                            scal_w(wd, ki, scale, wi_(1, iv));
                        }
                        wd[wi_(j - 1, iv)] = x11;
                        wd[wi_(j, iv)] = x21;
                        axpy_tw(wd, j - 2, -x11, it(1, j - 1), wi_(1, iv));
                        axpy_tw(wd, j - 2, -x21, it(1, j), wi_(1, iv));
                    }
                }

                // Copy the vector x or Q*x to VR and normalize.
                if !over {
                    // ------------------------------
                    // no back-transform: copy x to VR and normalize.
                    {
                        let vrd = vr.get_data_mut();
                        for q in 0..ki as usize {
                            vrd[ivr(1, is) + q] = work.get_data()[wi_(1, iv) + q];
                        }
                    }
                    let vv = vget(vr.get_data(), ivr(1, is), 1, ki as usize);
                    let ii = (kit.iamax)(ki, &vv, 1);
                    remax = one / vr.get_data()[ivr(ii, is)].abs();
                    let vrd = vr.get_data_mut();
                    scal_w(vrd, ki, remax, ivr(1, is));
                    for k in ki + 1..=n {
                        vrd[ivr(k, is)] = zero;
                    }
                } else if nb == 1 {
                    // ------------------------------
                    // version 1: back-transform each vector with GEMV,
                    // Q*x.
                    if ki > 1 {
                        let (am, ldam) =
                            blk(vr.get_data(), 0, ldvr_u, n as usize, (ki - 1) as usize);
                        let xv = vget(work.get_data(), wi_(1, iv), 1, (ki - 1) as usize);
                        let mut yv = vget(vr.get_data(), ivr(1, ki), 1, n as usize);
                        let beta = work.get_data()[wi_(ki, iv)];
                        (kit.gemv)(
                            Trans::NoTranspose,
                            n,
                            ki - 1,
                            one,
                            &am,
                            ldam,
                            &xv,
                            1,
                            beta,
                            &mut yv,
                            1,
                        )?;
                        vput(vr.get_data_mut(), ivr(1, ki), 1, n as usize, &yv);
                    }
                    let vv = vget(vr.get_data(), ivr(1, ki), 1, n as usize);
                    let ii = (kit.iamax)(n, &vv, 1);
                    remax = one / vr.get_data()[ivr(ii, ki)].abs();
                    scal_w(vr.get_data_mut(), n, remax, ivr(1, ki));
                } else {
                    // ------------------------------
                    // version 2: back-transform block of vectors with GEMM
                    // zero out below vector
                    let wd = work.get_data_mut();
                    for k in ki + 1..=n {
                        wd[wi_(k, iv)] = zero;
                    }
                    iscomplex[iv as usize] = ip;
                    // back-transform and normalization is done below
                }
            } else {
                // --------------------------------------------------------
                // Complex right eigenvector.
                //
                // Initial solve [ ( T(KI-1,KI-1) T(KI-1,KI) ) - (WR + I*WI)
                // ]*X = 0. [ ( T(KI,KI-1) T(KI,KI) ) ]
                {
                    let wd = work.get_data_mut();
                    if td[it(ki - 1, ki)].abs() >= td[it(ki, ki - 1)].abs() {
                        wd[wi_(ki - 1, iv - 1)] = one;
                        wd[wi_(ki, iv)] = wi / td[it(ki - 1, ki)];
                    } else {
                        wd[wi_(ki - 1, iv - 1)] = -wi / td[it(ki, ki - 1)];
                        wd[wi_(ki, iv)] = one;
                    }
                    wd[wi_(ki, iv - 1)] = zero;
                    wd[wi_(ki - 1, iv)] = zero;
                    // Form right-hand side.
                    for k in 1..=ki - 2 {
                        wd[wi_(k, iv - 1)] = -wd[wi_(ki - 1, iv - 1)] * td[it(k, ki - 1)];
                        wd[wi_(k, iv)] = -wd[wi_(ki, iv)] * td[it(k, ki)];
                    }
                }
                // Solve upper quasi-triangular system:
                // [ T(1:KI-2,1:KI-2) - (WR+i*WI) ]*X = SCALE*(WORK+i*WORK2)
                let mut jnxt = ki - 2;
                for j in (1..=ki - 2).rev() {
                    if j > jnxt {
                        continue;
                    }
                    let mut j1 = j;
                    let j2 = j;
                    jnxt = j - 1;
                    if j > 1 && td[it(j, j - 1)] != zero {
                        j1 = j - 1;
                        jnxt = j - 2;
                    }
                    if j1 == j2 {
                        // 1-by-1 diagonal block
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            false,
                            1,
                            2,
                            smin,
                            j,
                            j,
                            wi_(j, iv - 1),
                            wr,
                            wi,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let xd = |r: usize, c: usize| x.get_data()[r + 2 * c];
                        let (mut x11, mut x12) = (xd(0, 0), xd(0, 1));
                        // Scale X(1,1) and X(1,2) to avoid overflow when
                        // updating the right-hand side.
                        if xnorm > one && work.get_data()[(j - 1) as usize] > bignum / xnorm {
                            x11 = x11 / xnorm;
                            x12 = x12 / xnorm;
                            scale = scale / xnorm;
                        }
                        let wd = work.get_data_mut();
                        if scale != one {
                            scal_w(wd, ki, scale, wi_(1, iv - 1));
                            scal_w(wd, ki, scale, wi_(1, iv));
                        }
                        wd[wi_(j, iv - 1)] = x11;
                        wd[wi_(j, iv)] = x12;
                        // Update the right-hand side
                        axpy_tw(wd, j - 1, -x11, it(1, j), wi_(1, iv - 1));
                        axpy_tw(wd, j - 1, -x12, it(1, j), wi_(1, iv));
                    } else {
                        // 2-by-2 diagonal block
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            false,
                            2,
                            2,
                            smin,
                            j - 1,
                            j - 1,
                            wi_(j - 1, iv - 1),
                            wr,
                            wi,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let xd = |r: usize, c: usize| x.get_data()[r + 2 * c];
                        let (mut x11, mut x12, mut x21, mut x22) =
                            (xd(0, 0), xd(0, 1), xd(1, 0), xd(1, 1));
                        // Scale X to avoid overflow when updating the
                        // right-hand side.
                        if xnorm > one {
                            let beta = work.get_data()[(j - 2) as usize]
                                .max(work.get_data()[(j - 1) as usize]);
                            if beta > bignum / xnorm {
                                let rec = one / xnorm;
                                x11 = x11 * rec;
                                x12 = x12 * rec;
                                x21 = x21 * rec;
                                x22 = x22 * rec;
                                scale = scale * rec;
                            }
                        }
                        let wd = work.get_data_mut();
                        if scale != one {
                            scal_w(wd, ki, scale, wi_(1, iv - 1));
                            scal_w(wd, ki, scale, wi_(1, iv));
                        }
                        wd[wi_(j - 1, iv - 1)] = x11;
                        wd[wi_(j, iv - 1)] = x21;
                        wd[wi_(j - 1, iv)] = x12;
                        wd[wi_(j, iv)] = x22;
                        axpy_tw(wd, j - 2, -x11, it(1, j - 1), wi_(1, iv - 1));
                        axpy_tw(wd, j - 2, -x21, it(1, j), wi_(1, iv - 1));
                        axpy_tw(wd, j - 2, -x12, it(1, j - 1), wi_(1, iv));
                        axpy_tw(wd, j - 2, -x22, it(1, j), wi_(1, iv));
                    }
                }

                // Copy the vector x or Q*x to VR and normalize.
                if !over {
                    // ------------------------------
                    // no back-transform: copy x to VR and normalize.
                    {
                        let wd = work.get_data();
                        let vrd = vr.get_data_mut();
                        for q in 0..ki as usize {
                            vrd[ivr(1, is - 1) + q] = wd[wi_(1, iv - 1) + q];
                            vrd[ivr(1, is) + q] = wd[wi_(1, iv) + q];
                        }
                    }
                    emax = zero;
                    {
                        let vrd = vr.get_data();
                        for k in 1..=ki {
                            emax = emax.max(vrd[ivr(k, is - 1)].abs() + vrd[ivr(k, is)].abs());
                        }
                    }
                    remax = one / emax;
                    let vrd = vr.get_data_mut();
                    scal_w(vrd, ki, remax, ivr(1, is - 1));
                    scal_w(vrd, ki, remax, ivr(1, is));
                    for k in ki + 1..=n {
                        vrd[ivr(k, is - 1)] = zero;
                        vrd[ivr(k, is)] = zero;
                    }
                } else if nb == 1 {
                    // ------------------------------
                    // version 1: back-transform each vector with GEMV, Q*x.
                    if ki > 2 {
                        let (am, ldam) =
                            blk(vr.get_data(), 0, ldvr_u, n as usize, (ki - 2) as usize);
                        let xv = vget(work.get_data(), wi_(1, iv - 1), 1, (ki - 2) as usize);
                        let mut yv = vget(vr.get_data(), ivr(1, ki - 1), 1, n as usize);
                        let beta = work.get_data()[wi_(ki - 1, iv - 1)];
                        (kit.gemv)(
                            Trans::NoTranspose,
                            n,
                            ki - 2,
                            one,
                            &am,
                            ldam,
                            &xv,
                            1,
                            beta,
                            &mut yv,
                            1,
                        )?;
                        vput(vr.get_data_mut(), ivr(1, ki - 1), 1, n as usize, &yv);
                        let xv = vget(work.get_data(), wi_(1, iv), 1, (ki - 2) as usize);
                        let mut yv = vget(vr.get_data(), ivr(1, ki), 1, n as usize);
                        let beta = work.get_data()[wi_(ki, iv)];
                        (kit.gemv)(
                            Trans::NoTranspose,
                            n,
                            ki - 2,
                            one,
                            &am,
                            ldam,
                            &xv,
                            1,
                            beta,
                            &mut yv,
                            1,
                        )?;
                        vput(vr.get_data_mut(), ivr(1, ki), 1, n as usize, &yv);
                    } else {
                        let s1 = work.get_data()[wi_(ki - 1, iv - 1)];
                        let s2 = work.get_data()[wi_(ki, iv)];
                        let vrd = vr.get_data_mut();
                        scal_w(vrd, n, s1, ivr(1, ki - 1));
                        scal_w(vrd, n, s2, ivr(1, ki));
                    }
                    emax = zero;
                    {
                        let vrd = vr.get_data();
                        for k in 1..=n {
                            emax = emax.max(vrd[ivr(k, ki - 1)].abs() + vrd[ivr(k, ki)].abs());
                        }
                    }
                    remax = one / emax;
                    let vrd = vr.get_data_mut();
                    scal_w(vrd, n, remax, ivr(1, ki - 1));
                    scal_w(vrd, n, remax, ivr(1, ki));
                } else {
                    // ------------------------------
                    // version 2: back-transform block of vectors with GEMM
                    // zero out below vector
                    let wd = work.get_data_mut();
                    for k in ki + 1..=n {
                        wd[wi_(k, iv - 1)] = zero;
                        wd[wi_(k, iv)] = zero;
                    }
                    iscomplex[(iv - 1) as usize] = -ip;
                    iscomplex[iv as usize] = ip;
                    iv -= 1;
                    // back-transform and normalization is done below
                }
            }

            if nb > 1 {
                // --------------------------------------------------------
                // Blocked version of back-transform.
                // For complex case, KI2 includes both vectors (KI-1 and KI).
                let ki2 = if ip == 0 { ki } else { ki - 1 };

                // Columns IV:NB of work are valid vectors. When the number of
                // vectors stored reaches NB-1 or NB, or if this was last
                // vector, do the GEMM.
                if iv <= 2 || ki2 == 1 {
                    let kk = ki2 + nb - iv;
                    let cols = nb - iv + 1;
                    {
                        let (am, ldam) = blk(vr.get_data(), 0, ldvr_u, n as usize, kk as usize);
                        let (bm, ldbm) = blk(
                            work.get_data(),
                            wi_(1, iv),
                            n as usize,
                            kk as usize,
                            cols as usize,
                        );
                        let mut cm = FortranArray::new(
                            &vec![zero; (n as usize).max(1) * (cols as usize).max(1)],
                            &[(n as usize).max(1), (cols as usize).max(1)],
                        );
                        (kit.gemm)(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            n,
                            cols,
                            kk,
                            one,
                            &am,
                            ldam,
                            &bm,
                            ldbm,
                            zero,
                            &mut cm,
                            n.max(1),
                        )?;
                        let wd = work.get_data_mut();
                        for c in 0..cols as usize {
                            for r in 0..n as usize {
                                wd[wi_(1, nb + iv) + r + c * n as usize] =
                                    cm.get_data()[r + c * (n as usize).max(1)];
                            }
                        }
                    }
                    // normalize vectors
                    for k in iv..=nb {
                        if iscomplex[k as usize] == 0 {
                            // real eigenvector
                            let cv = vget(work.get_data(), wi_(1, nb + k), 1, n as usize);
                            let ii = (kit.iamax)(n, &cv, 1);
                            remax = one / work.get_data()[wi_(ii, nb + k)].abs();
                        } else if iscomplex[k as usize] == 1 {
                            // first eigenvector of conjugate pair
                            emax = zero;
                            let wd = work.get_data();
                            for ii in 1..=n {
                                emax = emax
                                    .max(wd[wi_(ii, nb + k)].abs() + wd[wi_(ii, nb + k + 1)].abs());
                            }
                            remax = one / emax;
                        }
                        // else if ISCOMPLEX(K).EQ.-1: second eigenvector of
                        // conjugate pair reuse same REMAX as previous K
                        scal_w(work.get_data_mut(), n, remax, wi_(1, nb + k));
                    }
                    // dlacpy('F', n, nb-iv+1, WORK(1+(NB+IV)*N), n, VR(1,KI2), ldvr)
                    {
                        let src = blk(
                            work.get_data(),
                            wi_(1, nb + iv),
                            n as usize,
                            n as usize,
                            cols as usize,
                        )
                        .0;
                        put_block(
                            vr.get_data_mut(),
                            ivr(1, ki2),
                            ldvr_u,
                            n as usize,
                            cols as usize,
                            &src,
                        );
                    }
                    iv = nb;
                } else {
                    iv -= 1;
                }
            } // blocked back-transform

            is -= 1;
            if ip != 0 {
                is -= 1;
            }
        }
    }

    if leftv {
        // ============================================================
        // Compute left eigenvectors.
        //
        // IV is index of column in current block. For complex left vector,
        // uses IV for real part and IV+1 for complex part. Non-blocked
        // version always uses IV=1; blocked version starts with IV=1, goes
        // up to NB-1 or NB. (Note the "0-th" column is used for 1-norms
        // computed above.)
        let mut iv = 1;
        let mut ip = 0;
        let mut is = 1;
        for ki in 1..=n {
            if ip == 1 {
                // previous iteration (ki-1) was first of conjugate pair, so
                // this ki is second of conjugate pair; skip to end of loop
                ip = -1;
                continue;
            } else if ki == n {
                // last column, so this ki must be real eigenvalue
                ip = 0;
            } else if td[it(ki + 1, ki)] == zero {
                // zero on sub-diagonal, so this ki is real eigenvalue
                ip = 0;
            } else {
                // non-zero on sub-diagonal, so this ki is first of conjugate
                // pair
                ip = 1;
            }

            if somev && !select[(ki - 1) as usize] {
                continue;
            }

            // Compute the KI-th eigenvalue (WR,WI).
            let wr = td[it(ki, ki)];
            let mut wi = zero;
            if ip != 0 {
                wi = td[it(ki, ki + 1)].abs().sqrt() * td[it(ki + 1, ki)].abs().sqrt();
            }
            let smin = (ulp * (wr.abs() + wi.abs())).max(smlnum);

            if ip == 0 {
                // --------------------------------------------------------
                // Real left eigenvector
                work.get_data_mut()[wi_(ki, iv)] = one;
                // Form right-hand side.
                for k in ki + 1..=n {
                    work.get_data_mut()[wi_(k, iv)] = -td[it(ki, k)];
                }
                // Solve transposed quasi-triangular system:
                // [ T(KI+1:N,KI+1:N) - WR ]**T * X = SCALE*WORK
                let mut vmax = one;
                let mut vcrit = bignum;
                let mut jnxt = ki + 1;
                for j in ki + 1..=n {
                    if j < jnxt {
                        continue;
                    }
                    let j1 = j;
                    let mut j2 = j;
                    jnxt = j + 1;
                    if j < n && td[it(j + 1, j)] != zero {
                        j2 = j + 1;
                        jnxt = j + 2;
                    }
                    if j1 == j2 {
                        // 1-by-1 diagonal block
                        // Scale if necessary to avoid overflow when forming
                        // the right-hand side.
                        if work.get_data()[(j - 1) as usize] > vcrit {
                            let rec = one / vmax;
                            scal_w(work.get_data_mut(), n - ki + 1, rec, wi_(ki, iv));
                            vmax = one;
                            vcrit = bignum;
                        }
                        let tv_o = it(ki + 1, j);
                        let tv_n = (j - ki - 1).max(0) as usize;
                        let tv = &td[tv_o..tv_o + tv_n];
                        let wv_o = wi_(ki + 1, iv);
                        let wv_n = (j - ki - 1).max(0) as usize;
                        let wv = &work.get_data()[wv_o..wv_o + wv_n];
                        let d = dot_slices(tv, wv);
                        let wd = work.get_data_mut();
                        wd[wi_(j, iv)] = wd[wi_(j, iv)] - d;
                        // Solve [ T(J,J) - WR ]**T * X = SCALE*WORK
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            false,
                            1,
                            1,
                            smin,
                            j,
                            j,
                            wi_(j, iv),
                            wr,
                            zero,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let x11 = x.get_data()[0];
                        let wd = work.get_data_mut();
                        // Scale if necessary
                        if scale != one {
                            scal_w(wd, n - ki + 1, scale, wi_(ki, iv));
                        }
                        wd[wi_(j, iv)] = x11;
                        vmax = wd[wi_(j, iv)].abs().gmax(vmax);
                        vcrit = bignum / vmax;
                    } else {
                        // 2-by-2 diagonal block
                        // Scale if necessary to avoid overflow when forming
                        // the right-hand side.
                        let beta =
                            work.get_data()[(j - 1) as usize].max(work.get_data()[j as usize]);
                        if beta > vcrit {
                            let rec = one / vmax;
                            scal_w(work.get_data_mut(), n - ki + 1, rec, wi_(ki, iv));
                            vmax = one;
                            vcrit = bignum;
                        }
                        let cnt = (j - ki - 1).max(0) as usize;
                        let tv_o = it(ki + 1, j);
                        let tv_n = cnt;
                        let tv = &td[tv_o..tv_o + tv_n];
                        let wv_o = wi_(ki + 1, iv);
                        let wv_n = cnt;
                        let wv = &work.get_data()[wv_o..wv_o + wv_n];
                        let d1 = dot_slices(tv, wv);
                        let tv2_o = it(ki + 1, j + 1);
                        let tv2_n = cnt;
                        let tv2 = &td[tv2_o..tv2_o + tv2_n];
                        let d2 = dot_slices(tv2, wv);
                        {
                            let wd = work.get_data_mut();
                            wd[wi_(j, iv)] = wd[wi_(j, iv)] - d1;
                            wd[wi_(j + 1, iv)] = wd[wi_(j + 1, iv)] - d2;
                        }
                        // Solve [ T(J,J)-WR   T(J,J+1)     ]**T * X = SCALE*( WORK1 )
                        //       [ T(J+1,J)    T(J+1,J+1)-WR ]             ( WORK2 )
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            true,
                            2,
                            1,
                            smin,
                            j,
                            j,
                            wi_(j, iv),
                            wr,
                            zero,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let (x11, x21) = (x.get_data()[0], x.get_data()[1]);
                        let wd = work.get_data_mut();
                        // Scale if necessary
                        if scale != one {
                            scal_w(wd, n - ki + 1, scale, wi_(ki, iv));
                        }
                        wd[wi_(j, iv)] = x11;
                        wd[wi_(j + 1, iv)] = x21;
                        vmax = wd[wi_(j, iv)]
                            .abs()
                            .gmax(wd[wi_(j + 1, iv)].abs())
                            .gmax(vmax);
                        vcrit = bignum / vmax;
                    }
                }

                // Copy the vector x or Q*x to VL and normalize.
                if !over {
                    // ------------------------------
                    // no back-transform: copy x to VL and normalize.
                    {
                        let wd = work.get_data();
                        let vld = vl.get_data_mut();
                        for q in 0..(n - ki + 1) as usize {
                            vld[ivl(ki, is) + q] = wd[wi_(ki, iv) + q];
                        }
                    }
                    let vv = vget(vl.get_data(), ivl(ki, is), 1, (n - ki + 1) as usize);
                    let ii = (kit.iamax)(n - ki + 1, &vv, 1) + ki - 1;
                    remax = one / vl.get_data()[ivl(ii, is)].abs();
                    let vld = vl.get_data_mut();
                    scal_w(vld, n - ki + 1, remax, ivl(ki, is));
                    for k in 1..ki {
                        vld[ivl(k, is)] = zero;
                    }
                } else if nb == 1 {
                    // ------------------------------
                    // version 1: back-transform each vector with GEMV, Q*x.
                    if ki < n {
                        let (am, ldam) = blk(
                            vl.get_data(),
                            ivl(1, ki + 1),
                            ldvl_u,
                            n as usize,
                            (n - ki) as usize,
                        );
                        let xv = vget(work.get_data(), wi_(ki + 1, iv), 1, (n - ki) as usize);
                        let mut yv = vget(vl.get_data(), ivl(1, ki), 1, n as usize);
                        let beta = work.get_data()[wi_(ki, iv)];
                        (kit.gemv)(
                            Trans::NoTranspose,
                            n,
                            n - ki,
                            one,
                            &am,
                            ldam,
                            &xv,
                            1,
                            beta,
                            &mut yv,
                            1,
                        )?;
                        vput(vl.get_data_mut(), ivl(1, ki), 1, n as usize, &yv);
                    }
                    let vv = vget(vl.get_data(), ivl(1, ki), 1, n as usize);
                    let ii = (kit.iamax)(n, &vv, 1);
                    remax = one / vl.get_data()[ivl(ii, ki)].abs();
                    scal_w(vl.get_data_mut(), n, remax, ivl(1, ki));
                } else {
                    // ------------------------------
                    // version 2: back-transform block of vectors with GEMM
                    // zero out above vector
                    // could go from KI-NV+1 to KI-1
                    let wd = work.get_data_mut();
                    for k in 1..ki {
                        wd[wi_(k, iv)] = zero;
                    }
                    iscomplex[iv as usize] = ip;
                    // back-transform and normalization is done below
                }
            } else {
                // --------------------------------------------------------
                // Complex left eigenvector.
                //
                // Initial solve: [ ( T(KI,KI) T(KI,KI+1) ) - (WR - I*WI) ]*X
                // = 0. [ ( T(KI+1,KI) T(KI+1,KI+1) ) ]
                {
                    let wd = work.get_data_mut();
                    if td[it(ki, ki + 1)].abs() >= td[it(ki + 1, ki)].abs() {
                        wd[wi_(ki, iv)] = wi / td[it(ki, ki + 1)];
                        wd[wi_(ki + 1, iv + 1)] = one;
                    } else {
                        wd[wi_(ki, iv)] = one;
                        wd[wi_(ki + 1, iv + 1)] = -wi / td[it(ki + 1, ki)];
                    }
                    wd[wi_(ki + 1, iv)] = zero;
                    wd[wi_(ki, iv + 1)] = zero;
                    // Form right-hand side.
                    for k in ki + 2..=n {
                        wd[wi_(k, iv)] = -wd[wi_(ki, iv)] * td[it(ki, k)];
                        wd[wi_(k, iv + 1)] = -wd[wi_(ki + 1, iv + 1)] * td[it(ki + 1, k)];
                    }
                }
                // Solve transposed quasi-triangular system:
                // [ T(KI+2:N,KI+2:N)**T - (WR-i*WI) ]*X = WORK1+i*WORK2
                let mut vmax = one;
                let mut vcrit = bignum;
                let mut jnxt = ki + 2;
                for j in ki + 2..=n {
                    if j < jnxt {
                        continue;
                    }
                    let j1 = j;
                    let mut j2 = j;
                    jnxt = j + 1;
                    if j < n && td[it(j + 1, j)] != zero {
                        j2 = j + 1;
                        jnxt = j + 2;
                    }
                    let cnt = (j - ki - 2).max(0) as usize;
                    if j1 == j2 {
                        // 1-by-1 diagonal block
                        // Scale if necessary to avoid overflow when forming
                        // the right-hand side elements.
                        if work.get_data()[(j - 1) as usize] > vcrit {
                            let rec = one / vmax;
                            scal_w(work.get_data_mut(), n - ki + 1, rec, wi_(ki, iv));
                            scal_w(work.get_data_mut(), n - ki + 1, rec, wi_(ki, iv + 1));
                            vmax = one;
                            vcrit = bignum;
                        }
                        let tv_o = it(ki + 2, j);
                        let tv_n = cnt;
                        let tv = &td[tv_o..tv_o + tv_n];
                        let w0_o = wi_(ki + 2, iv);
                        let w0_n = cnt;
                        let w0 = &work.get_data()[w0_o..w0_o + w0_n];
                        let w1_o = wi_(ki + 2, iv + 1);
                        let w1_n = cnt;
                        let w1 = &work.get_data()[w1_o..w1_o + w1_n];
                        let d0 = dot_slices(tv, w0);
                        let d1 = dot_slices(tv, w1);
                        {
                            let wd = work.get_data_mut();
                            wd[wi_(j, iv)] = wd[wi_(j, iv)] - d0;
                            wd[wi_(j, iv + 1)] = wd[wi_(j, iv + 1)] - d1;
                        }
                        // Solve [ T(J,J)-(WR-i*WI) ]*(X11+i*X12)= WK+I*WK2
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            false,
                            1,
                            2,
                            smin,
                            j,
                            j,
                            wi_(j, iv),
                            wr,
                            -wi,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let (x11, x12) = (x.get_data()[0], x.get_data()[2]);
                        let wd = work.get_data_mut();
                        // Scale if necessary
                        if scale != one {
                            scal_w(wd, n - ki + 1, scale, wi_(ki, iv));
                            scal_w(wd, n - ki + 1, scale, wi_(ki, iv + 1));
                        }
                        wd[wi_(j, iv)] = x11;
                        wd[wi_(j, iv + 1)] = x12;
                        vmax = wd[wi_(j, iv)]
                            .abs()
                            .gmax(wd[wi_(j, iv + 1)].abs())
                            .gmax(vmax);
                        vcrit = bignum / vmax;
                    } else {
                        // 2-by-2 diagonal block
                        // Scale if necessary to avoid overflow when forming
                        // the right-hand side elements.
                        let beta =
                            work.get_data()[(j - 1) as usize].max(work.get_data()[j as usize]);
                        if beta > vcrit {
                            let rec = one / vmax;
                            scal_w(work.get_data_mut(), n - ki + 1, rec, wi_(ki, iv));
                            scal_w(work.get_data_mut(), n - ki + 1, rec, wi_(ki, iv + 1));
                            vmax = one;
                            vcrit = bignum;
                        }
                        let tv_o = it(ki + 2, j);
                        let tv_n = cnt;
                        let tv = &td[tv_o..tv_o + tv_n];
                        let tv2_o = it(ki + 2, j + 1);
                        let tv2_n = cnt;
                        let tv2 = &td[tv2_o..tv2_o + tv2_n];
                        let w0_o = wi_(ki + 2, iv);
                        let w0_n = cnt;
                        let w0 = &work.get_data()[w0_o..w0_o + w0_n];
                        let w1_o = wi_(ki + 2, iv + 1);
                        let w1_n = cnt;
                        let w1 = &work.get_data()[w1_o..w1_o + w1_n];
                        let d00 = dot_slices(tv, w0);
                        let d01 = dot_slices(tv, w1);
                        let d10 = dot_slices(tv2, w0);
                        let d11 = dot_slices(tv2, w1);
                        {
                            let wd = work.get_data_mut();
                            wd[wi_(j, iv)] = wd[wi_(j, iv)] - d00;
                            wd[wi_(j, iv + 1)] = wd[wi_(j, iv + 1)] - d01;
                            wd[wi_(j + 1, iv)] = wd[wi_(j + 1, iv)] - d10;
                            wd[wi_(j + 1, iv + 1)] = wd[wi_(j + 1, iv + 1)] - d11;
                        }
                        // Solve 2-by-2 complex linear equation
                        // [ (T(j,j)   T(j,j+1)  )**T - (wr-i*wi)*I ]*X = SCALE*B
                        // [ (T(j+1,j) T(j+1,j+1))                  ]
                        laln2_call(
                            work.get_data(),
                            &mut x,
                            true,
                            2,
                            2,
                            smin,
                            j,
                            j,
                            wi_(j, iv),
                            wr,
                            -wi,
                            &mut scale,
                            &mut xnorm,
                            &mut ierr,
                        );
                        let xd = |r: usize, c: usize| x.get_data()[r + 2 * c];
                        let (x11, x12, x21, x22) = (xd(0, 0), xd(0, 1), xd(1, 0), xd(1, 1));
                        let wd = work.get_data_mut();
                        // Scale if necessary
                        if scale != one {
                            scal_w(wd, n - ki + 1, scale, wi_(ki, iv));
                            scal_w(wd, n - ki + 1, scale, wi_(ki, iv + 1));
                        }
                        wd[wi_(j, iv)] = x11;
                        wd[wi_(j, iv + 1)] = x12;
                        wd[wi_(j + 1, iv)] = x21;
                        wd[wi_(j + 1, iv + 1)] = x22;
                        vmax = x11
                            .abs()
                            .max(x12.abs())
                            .max(x21.abs())
                            .max(x22.abs())
                            .max(vmax);
                        vcrit = bignum / vmax;
                    }
                }

                // Copy the vector x or Q*x to VL and normalize.
                if !over {
                    // ------------------------------
                    // no back-transform: copy x to VL and normalize.
                    {
                        let wd = work.get_data();
                        let vld = vl.get_data_mut();
                        for q in 0..(n - ki + 1) as usize {
                            vld[ivl(ki, is) + q] = wd[wi_(ki, iv) + q];
                            vld[ivl(ki, is + 1) + q] = wd[wi_(ki, iv + 1) + q];
                        }
                    }
                    emax = zero;
                    {
                        let vld = vl.get_data();
                        for k in ki..=n {
                            emax = emax.max(vld[ivl(k, is)].abs() + vld[ivl(k, is + 1)].abs());
                        }
                    }
                    remax = one / emax;
                    let vld = vl.get_data_mut();
                    scal_w(vld, n - ki + 1, remax, ivl(ki, is));
                    scal_w(vld, n - ki + 1, remax, ivl(ki, is + 1));
                    for k in 1..ki {
                        vld[ivl(k, is)] = zero;
                        vld[ivl(k, is + 1)] = zero;
                    }
                } else if nb == 1 {
                    // ------------------------------
                    // version 1: back-transform each vector with GEMV, Q*x.
                    if ki < n - 1 {
                        let (am, ldam) = blk(
                            vl.get_data(),
                            ivl(1, ki + 2),
                            ldvl_u,
                            n as usize,
                            (n - ki - 1) as usize,
                        );
                        let xv = vget(work.get_data(), wi_(ki + 2, iv), 1, (n - ki - 1) as usize);
                        let mut yv = vget(vl.get_data(), ivl(1, ki), 1, n as usize);
                        let beta = work.get_data()[wi_(ki, iv)];
                        (kit.gemv)(
                            Trans::NoTranspose,
                            n,
                            n - ki - 1,
                            one,
                            &am,
                            ldam,
                            &xv,
                            1,
                            beta,
                            &mut yv,
                            1,
                        )?;
                        vput(vl.get_data_mut(), ivl(1, ki), 1, n as usize, &yv);
                        let xv = vget(
                            work.get_data(),
                            wi_(ki + 2, iv + 1),
                            1,
                            (n - ki - 1) as usize,
                        );
                        let mut yv = vget(vl.get_data(), ivl(1, ki + 1), 1, n as usize);
                        let beta = work.get_data()[wi_(ki + 1, iv + 1)];
                        (kit.gemv)(
                            Trans::NoTranspose,
                            n,
                            n - ki - 1,
                            one,
                            &am,
                            ldam,
                            &xv,
                            1,
                            beta,
                            &mut yv,
                            1,
                        )?;
                        vput(vl.get_data_mut(), ivl(1, ki + 1), 1, n as usize, &yv);
                    } else {
                        let s1 = work.get_data()[wi_(ki, iv)];
                        let s2 = work.get_data()[wi_(ki + 1, iv + 1)];
                        let vld = vl.get_data_mut();
                        scal_w(vld, n, s1, ivl(1, ki));
                        scal_w(vld, n, s2, ivl(1, ki + 1));
                    }
                    emax = zero;
                    {
                        let vld = vl.get_data();
                        for k in 1..=n {
                            emax = emax.max(vld[ivl(k, ki)].abs() + vld[ivl(k, ki + 1)].abs());
                        }
                    }
                    remax = one / emax;
                    let vld = vl.get_data_mut();
                    scal_w(vld, n, remax, ivl(1, ki));
                    scal_w(vld, n, remax, ivl(1, ki + 1));
                } else {
                    // ------------------------------
                    // version 2: back-transform block of vectors with GEMM
                    // zero out above vector
                    // could go from KI-NV+1 to KI-1
                    let wd = work.get_data_mut();
                    for k in 1..ki {
                        wd[wi_(k, iv)] = zero;
                        wd[wi_(k, iv + 1)] = zero;
                    }
                    iscomplex[iv as usize] = ip;
                    iscomplex[(iv + 1) as usize] = -ip;
                    iv += 1;
                    // back-transform and normalization is done below
                }
            }

            if nb > 1 {
                // --------------------------------------------------------
                // Blocked version of back-transform.
                // For complex case, KI2 includes both vectors (KI and KI+1).
                let ki2 = if ip == 0 { ki } else { ki + 1 };

                // Columns 1:IV of work are valid vectors. When the number of
                // vectors stored reaches NB-1 or NB, or if this was last
                // vector, do the GEMM.
                if iv >= nb - 1 || ki2 == n {
                    let kk = n - ki2 + iv;
                    {
                        let (am, ldam) = blk(
                            vl.get_data(),
                            ivl(1, ki2 - iv + 1),
                            ldvl_u,
                            n as usize,
                            kk as usize,
                        );
                        let (bm, ldbm) = blk(
                            work.get_data(),
                            wi_(ki2 - iv + 1, 1),
                            n as usize,
                            kk as usize,
                            iv as usize,
                        );
                        let mut cm = FortranArray::new(
                            &vec![zero; (n as usize).max(1) * (iv as usize).max(1)],
                            &[(n as usize).max(1), (iv as usize).max(1)],
                        );
                        (kit.gemm)(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            n,
                            iv,
                            kk,
                            one,
                            &am,
                            ldam,
                            &bm,
                            ldbm,
                            zero,
                            &mut cm,
                            n.max(1),
                        )?;
                        let wd = work.get_data_mut();
                        for c in 0..iv as usize {
                            for r in 0..n as usize {
                                wd[wi_(1, nb + 1) + r + c * n as usize] =
                                    cm.get_data()[r + c * (n as usize).max(1)];
                            }
                        }
                    }
                    // normalize vectors
                    for k in 1..=iv {
                        if iscomplex[k as usize] == 0 {
                            // real eigenvector
                            let cv = vget(work.get_data(), wi_(1, nb + k), 1, n as usize);
                            let ii = (kit.iamax)(n, &cv, 1);
                            remax = one / work.get_data()[wi_(ii, nb + k)].abs();
                        } else if iscomplex[k as usize] == 1 {
                            // first eigenvector of conjugate pair
                            emax = zero;
                            let wd = work.get_data();
                            for ii in 1..=n {
                                emax = emax
                                    .max(wd[wi_(ii, nb + k)].abs() + wd[wi_(ii, nb + k + 1)].abs());
                            }
                            remax = one / emax;
                        }
                        // else if ISCOMPLEX(K).EQ.-1: second eigenvector of
                        // conjugate pair reuse same REMAX as previous K
                        scal_w(work.get_data_mut(), n, remax, wi_(1, nb + k));
                    }
                    {
                        let src = blk(
                            work.get_data(),
                            wi_(1, nb + 1),
                            n as usize,
                            n as usize,
                            iv as usize,
                        )
                        .0;
                        put_block(
                            vl.get_data_mut(),
                            ivl(1, ki2 - iv + 1),
                            ldvl_u,
                            n as usize,
                            iv as usize,
                            &src,
                        );
                    }
                    iv = 1;
                } else {
                    iv += 1;
                }
            } // blocked back-transform

            is += 1;
            if ip != 0 {
                is += 1;
            }
        }
    }

    Ok(m)
}

// ---------------------------------------------------------------- complex ---

type Latrs<T, R> =
    fn(Uplo, Trans, Diag, bool, i32, &Fa<T>, i32, &mut Fa<T>, &mut Fa<R>) -> Result<R>;

#[derive(Clone, Copy)]
struct CKit<T: Number, R: RealScalar> {
    unfl: R,
    ulp: R,
    gemv: Gemv<T>,
    gemm: Gemm<T>,
    iamax: fn(i32, &Fa<T>, i32) -> i32,
    asum: fn(i32, &Fa<T>, i32) -> R,
    zdscal: fn(i32, R, &mut Fa<T>, i32),
    latrs: Latrs<T, R>,
}

macro_rules! ctrevc3_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $lam:ident, $gemv:ident,
     $gemm:ident, $iamax:ident, $asum:ident, $zdscal:ident, $latrs:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: EigSide,
            howmny: Howmny,
            select: &[bool],
            n: i32,
            t: &mut FortranArray<$t>,
            ldt: i32,
            vl: &mut FortranArray<$t>,
            ldvl: i32,
            vr: &mut FortranArray<$t>,
            ldvr: i32,
            mm: i32,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = CKit::<$t, $r> {
                unfl: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                gemv: $gemv,
                gemm: $gemm,
                iamax: $iamax,
                asum: $asum,
                zdscal: $zdscal,
                latrs: $latrs,
            };
            trevc3_complex(side, howmny, select, n, t, ldt, vl, ldvl, vr, ldvr, mm, work, rwork, $nm, &kit)
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(side: EigSide, howmny: Howmny, n: i32) -> i32 {
            maxwrk($nm, side, howmny, n)
        }
    };
}

ctrevc3_api!(
    /// Complex Single Precision implementation of `trevc3`
    ctrevc3,
    ctrevc3_work_size,
    Complex<f32>,
    f32,
    "CTREVC",
    slamch,
    cgemv,
    cgemm,
    icamax,
    scasum,
    csscal,
    clatrs
);
ctrevc3_api!(
    /// Complex Double Precision implementation of `trevc3`
    ztrevc3,
    ztrevc3_work_size,
    Complex<f64>,
    f64,
    "ZTREVC",
    dlamch,
    zgemv,
    zgemm,
    izamax,
    dzasum,
    zdscal,
    zlatrs
);

#[allow(
    unused_assignments,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn trevc3_complex<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    side: EigSide,
    howmny: Howmny,
    select: &[bool],
    n: i32,
    t: &mut Fa<T>,
    ldt: i32,
    vl: &mut Fa<T>,
    ldvl: i32,
    vr: &mut Fa<T>,
    ldvr: i32,
    mm: i32,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    name: &str,
    kit: &CKit<T, R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let cr = T::from_real;
    let cabs1 = |z: T| z.abs1();
    let bothv = side == EigSide::Both;
    let rightv = side == EigSide::Right || bothv;
    let leftv = side == EigSide::Left || bothv;
    let over = howmny == Howmny::Backtransform;
    let somev = howmny == Howmny::Selected;
    let lwork = work.get_data().len() as i32;
    let lrwork = rwork.get_data().len() as i32;

    let m = if somev {
        select
            .iter()
            .take(n.max(0) as usize)
            .filter(|&&b| b)
            .count() as i32
    } else {
        n
    };
    let mut nb = ilaenv(
        1,
        name,
        &format!("{}{}", side.to_char(), howmny.to_char()),
        n,
        -1,
        -1,
        -1,
    );
    let maxwrk = 1.max(n + 2 * n * nb);
    if lwork >= 1 {
        work.get_data_mut()[0] = T::from_real(R::from(f64::from(maxwrk)).expect("maxwrk"));
    }
    if lrwork >= 1 {
        rwork.get_data_mut()[0] = R::from(f64::from(1.max(n))).expect("n");
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if ldt < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDT must be at least max(1, N)",
        ));
    }
    if ldvl < 1 || (leftv && ldvl < n) {
        return Err(LapackError::invalid_argument(8, "LDVL is too small"));
    }
    if ldvr < 1 || (rightv && ldvr < n) {
        return Err(LapackError::invalid_argument(10, "LDVR is too small"));
    }
    if mm < m {
        return Err(LapackError::invalid_argument(11, "MM is too small"));
    }
    if lwork < 1.max(2 * n) {
        return Err(LapackError::invalid_argument(
            12,
            "WORK must have at least max(1, 2*N) elements",
        ));
    }
    if lrwork < 1.max(n) {
        return Err(LapackError::invalid_argument(
            13,
            "RWORK must have at least max(1, N) elements",
        ));
    }
    if n == 0 {
        return Ok(m);
    }

    let (ldt_u, ldvl_u, ldvr_u) = (ldt as usize, ldvl as usize, ldvr as usize);
    let it = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldt_u;
    let ivl = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldvl_u;
    let ivr = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldvr_u;
    let wi_ = |k: i32, v: i32| (k + v * n - 1) as usize;

    // Use blocked version of back-transformation if sufficient workspace.
    // Zero-out the workspace to avoid potential NaN propagation.
    if over && lwork >= n + 2 * n * NBMIN {
        nb = (lwork - n) / (2 * n);
        nb = nb.min(NBMAX);
        let wd = work.get_data_mut();
        for q in 0..(n * (1 + 2 * nb)) as usize {
            wd[q] = czero;
        }
    } else {
        nb = 1;
    }

    // Set the constants to control overflow.
    let unfl = kit.unfl;
    let ulp = kit.ulp;
    let smlnum = unfl * (R::from(f64::from(n)).expect("n") / ulp);

    // Store the diagonal elements of T in working array WORK.
    {
        let td = t.get_data();
        let wd = work.get_data_mut();
        for i in 1..=n {
            wd[(i - 1) as usize] = td[it(i, i)];
        }
    }
    // Compute 1-norm of each column of strictly upper triangular part of T to
    // control overflow in triangular solver.
    rwork.get_data_mut()[0] = zero;
    for j in 2..=n {
        let col = vget(t.get_data(), it(1, j), 1, (j - 1) as usize);
        rwork.get_data_mut()[(j - 1) as usize] = (kit.asum)(j - 1, &col, 1);
    }

    let mut remax = zero;

    if rightv {
        // ============================================================
        // Compute right eigenvectors.
        //
        // IV is index of column in current block. Non-blocked version always
        // uses IV=NB=1; blocked version starts with IV=NB, goes down to 1.
        // (Note the "0-th" column is used to store the original diagonal.)
        let mut iv = nb;
        let mut is = m;
        for ki in (1..=n).rev() {
            if somev && !select[(ki - 1) as usize] {
                continue;
            }
            let tkk = t.get_data()[it(ki, ki)];
            let smin = (ulp * cabs1(tkk)).max(smlnum);

            // --------------------------------------------------------
            // Complex right eigenvector
            work.get_data_mut()[wi_(ki, iv)] = cone;
            // Form right-hand side.
            for k in 1..ki {
                let v = -t.get_data()[it(k, ki)];
                work.get_data_mut()[wi_(k, iv)] = v;
            }
            // Solve upper triangular system:
            // [ T(1:KI-1,1:KI-1) - T(KI,KI) ]*X = SCALE*WORK.
            for k in 1..ki {
                let td = t.get_data_mut();
                td[it(k, k)] = td[it(k, k)] - tkk;
                if cabs1(td[it(k, k)]) < smin {
                    td[it(k, k)] = cr(smin);
                }
            }
            let mut scale = one;
            if ki > 1 {
                let mut xw = vget(work.get_data(), wi_(1, iv), 1, (ki - 1) as usize);
                scale = (kit.latrs)(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    true,
                    ki - 1,
                    &*t,
                    ldt,
                    &mut xw,
                    rwork,
                )?;
                vput(work.get_data_mut(), wi_(1, iv), 1, (ki - 1) as usize, &xw);
                work.get_data_mut()[wi_(ki, iv)] = cr(scale);
            }

            // Copy the vector x or Q*x to VR and normalize.
            if !over {
                // ------------------------------
                // no back-transform: copy x to VR and normalize.
                {
                    let wd = work.get_data();
                    let vrd = vr.get_data_mut();
                    for q in 0..ki as usize {
                        vrd[ivr(1, is) + q] = wd[wi_(1, iv) + q];
                    }
                }
                let vv = vget(vr.get_data(), ivr(1, is), 1, ki as usize);
                let ii = (kit.iamax)(ki, &vv, 1);
                remax = one / cabs1(vr.get_data()[ivr(ii, is)]);
                let mut col = vget(vr.get_data(), ivr(1, is), 1, ki as usize);
                (kit.zdscal)(ki, remax, &mut col, 1);
                vput(vr.get_data_mut(), ivr(1, is), 1, ki as usize, &col);
                let vrd = vr.get_data_mut();
                for k in ki + 1..=n {
                    vrd[ivr(k, is)] = czero;
                }
            } else if nb == 1 {
                // ------------------------------
                // version 1: back-transform each vector with GEMV, Q*x.
                if ki > 1 {
                    let (am, ldam) = blk(vr.get_data(), 0, ldvr_u, n as usize, (ki - 1) as usize);
                    let xv = vget(work.get_data(), wi_(1, iv), 1, (ki - 1) as usize);
                    let mut yv = vget(vr.get_data(), ivr(1, ki), 1, n as usize);
                    (kit.gemv)(
                        Trans::NoTranspose,
                        n,
                        ki - 1,
                        cone,
                        &am,
                        ldam,
                        &xv,
                        1,
                        cr(scale),
                        &mut yv,
                        1,
                    )?;
                    vput(vr.get_data_mut(), ivr(1, ki), 1, n as usize, &yv);
                }
                let vv = vget(vr.get_data(), ivr(1, ki), 1, n as usize);
                let ii = (kit.iamax)(n, &vv, 1);
                remax = one / cabs1(vr.get_data()[ivr(ii, ki)]);
                let mut col = vget(vr.get_data(), ivr(1, ki), 1, n as usize);
                (kit.zdscal)(n, remax, &mut col, 1);
                vput(vr.get_data_mut(), ivr(1, ki), 1, n as usize, &col);
            } else {
                // ------------------------------
                // version 2: back-transform block of vectors with GEMM zero
                // out below vector
                {
                    let wd = work.get_data_mut();
                    for k in ki + 1..=n {
                        wd[wi_(k, iv)] = czero;
                    }
                }
                // Columns IV:NB of work are valid vectors. When the number of
                // vectors stored reaches NB, or if this was last vector, do
                // the GEMM
                if iv == 1 || ki == 1 {
                    let kk = ki + nb - iv;
                    let cols = nb - iv + 1;
                    {
                        let (am, ldam) = blk(vr.get_data(), 0, ldvr_u, n as usize, kk as usize);
                        let (bm, ldbm) = blk(
                            work.get_data(),
                            wi_(1, iv),
                            n as usize,
                            kk as usize,
                            cols as usize,
                        );
                        let mut cm = FortranArray::new(
                            &vec![czero; (n as usize).max(1) * (cols as usize).max(1)],
                            &[(n as usize).max(1), (cols as usize).max(1)],
                        );
                        (kit.gemm)(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            n,
                            cols,
                            kk,
                            cone,
                            &am,
                            ldam,
                            &bm,
                            ldbm,
                            czero,
                            &mut cm,
                            n.max(1),
                        )?;
                        let wd = work.get_data_mut();
                        for c in 0..cols as usize {
                            for r in 0..n as usize {
                                wd[wi_(1, nb + iv) + r + c * n as usize] =
                                    cm.get_data()[r + c * (n as usize).max(1)];
                            }
                        }
                    }
                    // normalize vectors
                    for k in iv..=nb {
                        let cv = vget(work.get_data(), wi_(1, nb + k), 1, n as usize);
                        let ii = (kit.iamax)(n, &cv, 1);
                        remax = one / cabs1(work.get_data()[wi_(ii, nb + k)]);
                        let mut col = vget(work.get_data(), wi_(1, nb + k), 1, n as usize);
                        (kit.zdscal)(n, remax, &mut col, 1);
                        vput(work.get_data_mut(), wi_(1, nb + k), 1, n as usize, &col);
                    }
                    {
                        let src = blk(
                            work.get_data(),
                            wi_(1, nb + iv),
                            n as usize,
                            n as usize,
                            cols as usize,
                        )
                        .0;
                        put_block(
                            vr.get_data_mut(),
                            ivr(1, ki),
                            ldvr_u,
                            n as usize,
                            cols as usize,
                            &src,
                        );
                    }
                    iv = nb;
                } else {
                    iv -= 1;
                }
            }

            // Restore the original diagonal elements of T.
            for k in 1..ki {
                let v = work.get_data()[(k - 1) as usize];
                t.get_data_mut()[it(k, k)] = v;
            }
            is -= 1;
        }
    }

    if leftv {
        // ============================================================
        // Compute left eigenvectors.
        //
        // IV is index of column in current block. Non-blocked version always
        // uses IV=1; blocked version starts with IV=1, goes up to NB. (Note
        // the "0-th" column is used to store the original diagonal.)
        let mut iv = 1;
        let mut is = 1;
        for ki in 1..=n {
            if somev && !select[(ki - 1) as usize] {
                continue;
            }
            let tkk = t.get_data()[it(ki, ki)];
            let smin = (ulp * cabs1(tkk)).max(smlnum);

            work.get_data_mut()[wi_(ki, iv)] = cone;
            // Form right-hand side.
            for k in ki + 1..=n {
                let v = -t.get_data()[it(ki, k)].conjugate();
                work.get_data_mut()[wi_(k, iv)] = v;
            }
            // Solve conjugate-transposed triangular system:
            // [ T(KI+1:N,KI+1:N) - T(KI,KI) ]**H * X = SCALE*WORK.
            for k in ki + 1..=n {
                let td = t.get_data_mut();
                td[it(k, k)] = td[it(k, k)] - tkk;
                if cabs1(td[it(k, k)]) < smin {
                    td[it(k, k)] = cr(smin);
                }
            }
            let mut scale = one;
            if ki < n {
                let (tm, ldtm) = blk(
                    t.get_data(),
                    it(ki + 1, ki + 1),
                    ldt_u,
                    (n - ki) as usize,
                    (n - ki) as usize,
                );
                let mut xw = vget(work.get_data(), wi_(ki + 1, iv), 1, (n - ki) as usize);
                scale = (kit.latrs)(
                    Uplo::Upper,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    true,
                    n - ki,
                    &tm,
                    ldtm,
                    &mut xw,
                    rwork,
                )?;
                vput(
                    work.get_data_mut(),
                    wi_(ki + 1, iv),
                    1,
                    (n - ki) as usize,
                    &xw,
                );
                work.get_data_mut()[wi_(ki, iv)] = cr(scale);
            }

            // Copy the vector x or Q*x to VL and normalize.
            if !over {
                // ------------------------------
                // no back-transform: copy x to VL and normalize.
                {
                    let wd = work.get_data();
                    let vld = vl.get_data_mut();
                    for q in 0..(n - ki + 1) as usize {
                        vld[ivl(ki, is) + q] = wd[wi_(ki, iv) + q];
                    }
                }
                let vv = vget(vl.get_data(), ivl(ki, is), 1, (n - ki + 1) as usize);
                let ii = (kit.iamax)(n - ki + 1, &vv, 1) + ki - 1;
                remax = one / cabs1(vl.get_data()[ivl(ii, is)]);
                let mut col = vget(vl.get_data(), ivl(ki, is), 1, (n - ki + 1) as usize);
                (kit.zdscal)(n - ki + 1, remax, &mut col, 1);
                vput(
                    vl.get_data_mut(),
                    ivl(ki, is),
                    1,
                    (n - ki + 1) as usize,
                    &col,
                );
                let vld = vl.get_data_mut();
                for k in 1..ki {
                    vld[ivl(k, is)] = czero;
                }
            } else if nb == 1 {
                // ------------------------------
                // version 1: back-transform each vector with GEMV, Q*x.
                if ki < n {
                    let (am, ldam) = blk(
                        vl.get_data(),
                        ivl(1, ki + 1),
                        ldvl_u,
                        n as usize,
                        (n - ki) as usize,
                    );
                    let xv = vget(work.get_data(), wi_(ki + 1, iv), 1, (n - ki) as usize);
                    let mut yv = vget(vl.get_data(), ivl(1, ki), 1, n as usize);
                    (kit.gemv)(
                        Trans::NoTranspose,
                        n,
                        n - ki,
                        cone,
                        &am,
                        ldam,
                        &xv,
                        1,
                        cr(scale),
                        &mut yv,
                        1,
                    )?;
                    vput(vl.get_data_mut(), ivl(1, ki), 1, n as usize, &yv);
                }
                let vv = vget(vl.get_data(), ivl(1, ki), 1, n as usize);
                let ii = (kit.iamax)(n, &vv, 1);
                remax = one / cabs1(vl.get_data()[ivl(ii, ki)]);
                let mut col = vget(vl.get_data(), ivl(1, ki), 1, n as usize);
                (kit.zdscal)(n, remax, &mut col, 1);
                vput(vl.get_data_mut(), ivl(1, ki), 1, n as usize, &col);
            } else {
                // ------------------------------
                // version 2: back-transform block of vectors with GEMM zero
                // out above vector could go from KI-IV+1 to KI-1
                {
                    let wd = work.get_data_mut();
                    for k in 1..ki {
                        wd[wi_(k, iv)] = czero;
                    }
                }
                // Columns 1:IV of work are valid vectors. When the number of
                // vectors stored reaches NB, or if this was last vector, do
                // the GEMM
                if iv == nb || ki == n {
                    let kk = n - ki + iv;
                    {
                        let (am, ldam) = blk(
                            vl.get_data(),
                            ivl(1, ki - iv + 1),
                            ldvl_u,
                            n as usize,
                            kk as usize,
                        );
                        let (bm, ldbm) = blk(
                            work.get_data(),
                            wi_(ki - iv + 1, 1),
                            n as usize,
                            kk as usize,
                            iv as usize,
                        );
                        let mut cm = FortranArray::new(
                            &vec![czero; (n as usize).max(1) * (iv as usize).max(1)],
                            &[(n as usize).max(1), (iv as usize).max(1)],
                        );
                        (kit.gemm)(
                            Trans::NoTranspose,
                            Trans::NoTranspose,
                            n,
                            iv,
                            kk,
                            cone,
                            &am,
                            ldam,
                            &bm,
                            ldbm,
                            czero,
                            &mut cm,
                            n.max(1),
                        )?;
                        let wd = work.get_data_mut();
                        for c in 0..iv as usize {
                            for r in 0..n as usize {
                                wd[wi_(1, nb + 1) + r + c * n as usize] =
                                    cm.get_data()[r + c * (n as usize).max(1)];
                            }
                        }
                    }
                    // normalize vectors
                    for k in 1..=iv {
                        let cv = vget(work.get_data(), wi_(1, nb + k), 1, n as usize);
                        let ii = (kit.iamax)(n, &cv, 1);
                        remax = one / cabs1(work.get_data()[wi_(ii, nb + k)]);
                        let mut col = vget(work.get_data(), wi_(1, nb + k), 1, n as usize);
                        (kit.zdscal)(n, remax, &mut col, 1);
                        vput(work.get_data_mut(), wi_(1, nb + k), 1, n as usize, &col);
                    }
                    {
                        let src = blk(
                            work.get_data(),
                            wi_(1, nb + 1),
                            n as usize,
                            n as usize,
                            iv as usize,
                        )
                        .0;
                        put_block(
                            vl.get_data_mut(),
                            ivl(1, ki - iv + 1),
                            ldvl_u,
                            n as usize,
                            iv as usize,
                            &src,
                        );
                    }
                    iv = 1;
                } else {
                    iv += 1;
                }
            }

            // Restore the original diagonal elements of T.
            for k in ki + 1..=n {
                let v = work.get_data()[(k - 1) as usize];
                t.get_data_mut()[it(k, k)] = v;
            }
            is += 1;
        }
    }
    let _ = remax;
    Ok(m)
}
