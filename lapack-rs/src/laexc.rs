//! Swaps adjacent diagonal blocks of an upper quasi-triangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laexc` swaps adjacent diagonal blocks `T11` and `T22` of order `n1` and
//! `n2` respectively, starting at row/column `j1` of the upper
//! quasi-triangular matrix `T` (real) or of the upper triangular matrix `T`
//! (complex, where both blocks are `1 x 1`) by an orthogonal (unitary)
//! similarity transformation. `T` must be in Schur canonical form (each
//! 2-by-2 diagonal block having its diagonal elements equal and its
//! off-diagonal elements of opposite sign).
//!
//! # Arguments
//! - `wantq`: `true` to update the matrix `Q` of Schur vectors.
//! - `n`: The order of `T`.
//! - `t`, `ldt`: `[in,out]` the matrix `T`.
//! - `q`, `ldq`: `[in,out]` the matrix `Q`, if `wantq`.
//! - `j1`: The index of the first row of the first block `T11`.
//! - `n1`, `n2` (real only): The orders of the blocks (`0`, `1` or `2`).
//! - `work` (real only): Scratch, dimension `n`.
//!
//! # Returns
//! Real: `Ok(0)` on success; `Ok(1)` if the transformed matrix `T` would be
//! too far from Schur form, in which case the blocks are not swapped and `T`
//! and `Q` are unchanged. Complex: `Ok(())`.
//!
//! # Note
//! The reference does no argument checking.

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

use fortran_array::prelude::*;

use crate::error::Result;
use crate::helpers::blocks::{block, put_block};
use crate::lahqr::rot_in;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{dlange, slange};
use crate::lanv2::{dlanv2, slanv2};
use crate::larfg::{dlarfg, slarfg};
use crate::larfx::{dlarfx, slarfx};
use crate::lartg::{dlartg, slartg};
use crate::lasy2::{dlasy2, slasy2};
use crate::options::{Norm, Side};

type Lasy2<R> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    &mut R,
    &mut FortranArray<R>,
    i32,
    &mut R,
    &mut i32,
);
type Larfx<R> =
    fn(Side, i32, i32, &FortranArray<R>, R, &mut FortranArray<R>, i32, &mut FortranArray<R>);
type Lange<R> = fn(Norm, i32, i32, &FortranArray<R>, i32, &mut FortranArray<R>) -> R;

#[derive(Clone, Copy)]
struct Kit<R: RealScalar> {
    eps: R,
    safmin: R,
    lasy2: Lasy2<R>,
    larfx: Larfx<R>,
    lange: Lange<R>,
    lartg: fn(R, R, &mut R, &mut R, &mut R),
    larfg: fn(i32, &mut R, &mut FortranArray<R>, i32, &mut R),
    lanv2: fn(&mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R),
}

macro_rules! laexc_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $lasy2:ident, $larfx:ident, $lange:ident,
     $lartg:ident, $larfg:ident, $lanv2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantq: bool,
            n: i32,
            t: &mut FortranArray<$r>,
            ldt: i32,
            q: &mut FortranArray<$r>,
            ldq: i32,
            j1: i32,
            n1: i32,
            n2: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                eps: $lam(MachineParam::Precision),
                safmin: $lam(MachineParam::SafeMin),
                lasy2: $lasy2,
                larfx: $larfx,
                lange: $lange,
                lartg: $lartg,
                larfg: $larfg,
                lanv2: $lanv2,
            };
            laexc(wantq, n, t, ldt, q, ldq, j1, n1, n2, work, &kit)
        }
    };
}

laexc_wrapper!(
    /// Real Single Precision implementation of `laexc`
    slaexc,
    f32,
    slamch,
    slasy2,
    slarfx,
    slange,
    slartg,
    slarfg,
    slanv2
);
laexc_wrapper!(
    /// Real Double Precision implementation of `laexc`
    dlaexc,
    f64,
    dlamch,
    dlasy2,
    dlarfx,
    dlange,
    dlartg,
    dlarfg,
    dlanv2
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn laexc<R: RealScalar>(
    wantq: bool,
    n: i32,
    t: &mut FortranArray<R>,
    ldt: i32,
    q: &mut FortranArray<R>,
    ldq: i32,
    j1: i32,
    n1: i32,
    n2: i32,
    work: &mut FortranArray<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let ten = R::from(10.0_f64).expect("10");
    if n == 0 || n1 == 0 || n2 == 0 {
        return Ok(0);
    }
    if j1 + n1 > n {
        return Ok(0);
    }
    let (ldt_u, ldq_u) = (ldt as usize, ldq as usize);
    let it = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldt_u;
    let iq = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldq_u;
    let td = t.get_data_mut();
    let qd = q.get_data_mut();
    let j2 = j1 + 1;
    let mut j3 = j1 + 2;
    let mut j4 = j1 + 3;

    // Apply `larfx` to the `rows x cols` block of `data` at `off`.
    let larfx = |side: Side,
                 rows: i32,
                 cols: i32,
                 u: &FortranArray<R>,
                 tau: R,
                 data: &mut [R],
                 off: usize,
                 ld: usize,
                 work: &mut FortranArray<R>| {
        let (mut c, ldc) = (
            block(data, off, ld, rows as usize, cols as usize),
            rows.max(1),
        );
        (kit.larfx)(side, rows, cols, u, tau, &mut c, ldc, work);
        put_block(data, off, ld, rows as usize, cols as usize, &c);
    };

    if n1 == 1 && n2 == 1 {
        // Swap two 1-by-1 blocks.
        let t11 = td[it(j1, j1)];
        let t22 = td[it(j2, j2)];
        // Determine the transformation to perform the interchange.
        let (mut cs, mut sn, mut temp) = (zero, zero, zero);
        (kit.lartg)(td[it(j1, j2)], t22 - t11, &mut cs, &mut sn, &mut temp);
        // Apply transformation to the matrix T.
        if j3 <= n {
            rot_in(
                td,
                (n - j1 - 1) as usize,
                (it(j1, j3), ldt_u),
                (it(j2, j3), ldt_u),
                cs,
                sn,
            );
        }
        rot_in(
            td,
            (j1 - 1) as usize,
            (it(1, j1), 1),
            (it(1, j2), 1),
            cs,
            sn,
        );
        td[it(j1, j1)] = t22;
        td[it(j2, j2)] = t11;
        if wantq {
            // Accumulate transformation in the matrix Q.
            rot_in(qd, n as usize, (iq(1, j1), 1), (iq(1, j2), 1), cs, sn);
        }
        return Ok(0);
    }

    // Swapping involves at least one 2-by-2 block. Copy the diagonal block
    // of order N1+N2 to the local array D and compute its norm.
    let nd = n1 + n2;
    let d = block(td, it(j1, j1), ldt_u, nd as usize, nd as usize);
    // `block` is compact (ld = nd); the reference's local D has LDD = 4.
    let mut d4 = vec![zero; 16];
    for c in 0..nd as usize {
        for r in 0..nd as usize {
            d4[r + 4 * c] = d.get_data()[r + nd as usize * c];
        }
    }
    let mut dm = FortranArray::new(&d4, &[4, 4]);
    let dnorm = (kit.lange)(Norm::Max, nd, nd, &dm, 4, work);
    // Compute machine-dependent threshold for test for accepting swap.
    let eps = kit.eps;
    let smlnum = kit.safmin / eps;
    let thresh = (ten * eps * dnorm).max(smlnum);
    // Solve T11*X - X*T22 = scale*T12 for X.
    let (n1u, n2u) = (n1 as usize, n2 as usize);
    let tl = block(dm.get_data(), 0, 4, n1u, n1u);
    let tr = block(dm.get_data(), (n1u) + 4 * (n1u), 4, n2u, n2u);
    let bb = block(dm.get_data(), 4 * n1u, 4, n1u, n2u);
    let mut x = FortranArray::new(&[zero; 4], &[2, 2]);
    let (mut scale, mut xnorm, mut ierr) = (zero, zero, 0);
    (kit.lasy2)(
        false,
        false,
        -1,
        n1,
        n2,
        &tl,
        n1.max(1),
        &tr,
        n2.max(1),
        &bb,
        n1.max(1),
        &mut scale,
        &mut x,
        2,
        &mut xnorm,
        &mut ierr,
    );
    let xv = |r: i32, c: i32| x.get_data()[(r - 1) as usize + 2 * (c - 1) as usize];
    let dv =
        |m: &FortranArray<R>, r: i32, c: i32| m.get_data()[(r - 1) as usize + 4 * (c - 1) as usize];
    let k = n1 + n1 + n2 - 3;
    let mut u = FortranArray::new(&[zero; 3], &[3]);
    let mut u1 = FortranArray::new(&[zero; 3], &[3]);
    let mut u2 = FortranArray::new(&[zero; 3], &[3]);
    let dwin = |dm: &mut FortranArray<R>,
                side: Side,
                rows: i32,
                cols: i32,
                uu: &FortranArray<R>,
                tau: R,
                r0: i32,
                c0: i32,
                work: &mut FortranArray<R>| {
        let off = (r0 - 1) as usize + 4 * (c0 - 1) as usize;
        let mut data = dm.get_data().to_vec();
        larfx(side, rows, cols, uu, tau, &mut data, off, 4, work);
        dm.get_data_mut().copy_from_slice(&data);
    };

    // Computes a 3-element reflector with `alpha` at index `ia` of `v`
    // (the rest being the vector part); leaves `v` holding the reflector
    // vector with `v[ia]` set to one.
    let reflector = |v: &mut FortranArray<R>, ia: usize| -> R {
        let mut alpha = v.get_data()[ia];
        let others: Vec<R> = (0..3)
            .filter(|&q| q != ia)
            .map(|q| v.get_data()[q])
            .collect();
        let mut xx = FortranArray::new(&others, &[2]);
        let mut tau = zero;
        (kit.larfg)(3, &mut alpha, &mut xx, 1, &mut tau);
        let mut out = [zero; 3];
        out[ia] = alpha;
        let mut qi = 0;
        for (q, o) in out.iter_mut().enumerate() {
            if q != ia {
                *o = xx.get_data()[qi];
                qi += 1;
            }
        }
        for (q, o) in out.iter().enumerate() {
            v.get_data_mut()[q] = *o;
        }
        tau
    };

    let swap_failed;
    match k {
        1 => {
            // N1 = 1, N2 = 2: generate elementary reflector H so that:
            // ( scale, X11, X12 ) H = ( 0, 0, * )
            u.get_data_mut()[0] = scale;
            u.get_data_mut()[1] = xv(1, 1);
            u.get_data_mut()[2] = xv(1, 2);
            let tau = reflector(&mut u, 2);
            u.get_data_mut()[2] = one;
            let t11 = td[it(j1, j1)];
            // Perform swap provisionally on diagonal block in D.
            dwin(&mut dm, Side::Left, 3, 3, &u, tau, 1, 1, work);
            dwin(&mut dm, Side::Right, 3, 3, &u, tau, 1, 1, work);
            // Test whether to reject swap.
            if dv(&dm, 3, 1)
                .abs()
                .max(dv(&dm, 3, 2).abs())
                .max((dv(&dm, 3, 3) - t11).abs())
                > thresh
            {
                swap_failed = true;
            } else {
                swap_failed = false;
                // Accept swap: apply transformation to the entire matrix T.
                larfx(
                    Side::Left,
                    3,
                    n - j1 + 1,
                    &u,
                    tau,
                    td,
                    it(j1, j1),
                    ldt_u,
                    work,
                );
                larfx(Side::Right, j2, 3, &u, tau, td, it(1, j1), ldt_u, work);
                td[it(j3, j1)] = zero;
                td[it(j3, j2)] = zero;
                td[it(j3, j3)] = t11;
                if wantq {
                    // Accumulate transformation in the matrix Q.
                    larfx(Side::Right, n, 3, &u, tau, qd, iq(1, j1), ldq_u, work);
                }
            }
        }
        2 => {
            // N1 = 2, N2 = 1: generate elementary reflector H so that:
            // H ( -X11 ) = ( * )
            //   ( -X21 ) = ( 0 )
            //   ( scale) = ( 0 )
            u.get_data_mut()[0] = -xv(1, 1);
            u.get_data_mut()[1] = -xv(2, 1);
            u.get_data_mut()[2] = scale;
            let tau = reflector(&mut u, 0);
            u.get_data_mut()[0] = one;
            let t33 = td[it(j3, j3)];
            // Perform swap provisionally on diagonal block in D.
            dwin(&mut dm, Side::Left, 3, 3, &u, tau, 1, 1, work);
            dwin(&mut dm, Side::Right, 3, 3, &u, tau, 1, 1, work);
            // Test whether to reject swap.
            if dv(&dm, 2, 1)
                .abs()
                .max(dv(&dm, 3, 1).abs())
                .max((dv(&dm, 1, 1) - t33).abs())
                > thresh
            {
                swap_failed = true;
            } else {
                swap_failed = false;
                // Accept swap: apply transformation to the entire matrix T.
                larfx(Side::Right, j3, 3, &u, tau, td, it(1, j1), ldt_u, work);
                larfx(Side::Left, 3, n - j1, &u, tau, td, it(j1, j2), ldt_u, work);
                td[it(j1, j1)] = t33;
                td[it(j2, j1)] = zero;
                td[it(j3, j1)] = zero;
                if wantq {
                    larfx(Side::Right, n, 3, &u, tau, qd, iq(1, j1), ldq_u, work);
                }
            }
        }
        _ => {
            // N1 = 2, N2 = 2: generate elementary reflectors H(1) and H(2) so
            // that: H(2) H(1) ( -X11 -X12 ) = ( *  * )
            //                 ( -X21 -X22 )   ( 0  * )
            //                 (scale  0   )   ( 0  0 )
            //                 (  0  scale )   ( 0  0 )
            u1.get_data_mut()[0] = -xv(1, 1);
            u1.get_data_mut()[1] = -xv(2, 1);
            u1.get_data_mut()[2] = scale;
            let tau1 = reflector(&mut u1, 0);
            u1.get_data_mut()[0] = one;
            let u1d = |q: usize| u1.get_data()[q];
            let temp = -tau1 * (xv(1, 2) + u1d(1) * xv(2, 2));
            u2.get_data_mut()[0] = -temp * u1d(1) - xv(2, 2);
            u2.get_data_mut()[1] = -temp * u1d(2);
            u2.get_data_mut()[2] = scale;
            let tau2 = reflector(&mut u2, 0);
            u2.get_data_mut()[0] = one;
            // Perform swap provisionally on diagonal block in D.
            dwin(&mut dm, Side::Left, 3, 4, &u1, tau1, 1, 1, work);
            dwin(&mut dm, Side::Right, 4, 3, &u1, tau1, 1, 1, work);
            dwin(&mut dm, Side::Left, 3, 4, &u2, tau2, 2, 1, work);
            dwin(&mut dm, Side::Right, 4, 3, &u2, tau2, 1, 2, work);
            // Test whether to reject swap.
            if dv(&dm, 3, 1)
                .abs()
                .max(dv(&dm, 3, 2).abs())
                .max(dv(&dm, 4, 1).abs())
                .max(dv(&dm, 4, 2).abs())
                > thresh
            {
                swap_failed = true;
            } else {
                swap_failed = false;
                // Accept swap: apply transformation to the entire matrix T.
                larfx(
                    Side::Left,
                    3,
                    n - j1 + 1,
                    &u1,
                    tau1,
                    td,
                    it(j1, j1),
                    ldt_u,
                    work,
                );
                larfx(Side::Right, j4, 3, &u1, tau1, td, it(1, j1), ldt_u, work);
                larfx(
                    Side::Left,
                    3,
                    n - j1 + 1,
                    &u2,
                    tau2,
                    td,
                    it(j2, j1),
                    ldt_u,
                    work,
                );
                larfx(Side::Right, j4, 3, &u2, tau2, td, it(1, j2), ldt_u, work);
                td[it(j3, j1)] = zero;
                td[it(j3, j2)] = zero;
                td[it(j4, j1)] = zero;
                td[it(j4, j2)] = zero;
                if wantq {
                    // Accumulate transformation in the matrix Q.
                    larfx(Side::Right, n, 3, &u1, tau1, qd, iq(1, j1), ldq_u, work);
                    larfx(Side::Right, n, 3, &u2, tau2, qd, iq(1, j2), ldq_u, work);
                }
            }
        }
    }
    if swap_failed {
        // Exit with INFO = 1 if swap was rejected.
        return Ok(1);
    }

    if n2 == 2 {
        // Standardize new 2-by-2 block T11.
        let (mut a, mut b, mut c, mut dd) = (
            td[it(j1, j1)],
            td[it(j1, j2)],
            td[it(j2, j1)],
            td[it(j2, j2)],
        );
        let (mut wr1, mut wi1, mut wr2, mut wi2, mut cs, mut sn) =
            (zero, zero, zero, zero, zero, zero);
        (kit.lanv2)(
            &mut a, &mut b, &mut c, &mut dd, &mut wr1, &mut wi1, &mut wr2, &mut wi2, &mut cs,
            &mut sn,
        );
        td[it(j1, j1)] = a;
        td[it(j1, j2)] = b;
        td[it(j2, j1)] = c;
        td[it(j2, j2)] = dd;
        rot_in(
            td,
            (n - j1 - 1).max(0) as usize,
            (it(j1, j1 + 2), ldt_u),
            (it(j2, j1 + 2), ldt_u),
            cs,
            sn,
        );
        rot_in(
            td,
            (j1 - 1) as usize,
            (it(1, j1), 1),
            (it(1, j2), 1),
            cs,
            sn,
        );
        if wantq {
            rot_in(qd, n as usize, (iq(1, j1), 1), (iq(1, j2), 1), cs, sn);
        }
    }
    if n1 == 2 {
        // Standardize new 2-by-2 block T22.
        j3 = j1 + n2;
        j4 = j3 + 1;
        let (mut a, mut b, mut c, mut dd) = (
            td[it(j3, j3)],
            td[it(j3, j4)],
            td[it(j4, j3)],
            td[it(j4, j4)],
        );
        let (mut wr1, mut wi1, mut wr2, mut wi2, mut cs, mut sn) =
            (zero, zero, zero, zero, zero, zero);
        (kit.lanv2)(
            &mut a, &mut b, &mut c, &mut dd, &mut wr1, &mut wi1, &mut wr2, &mut wi2, &mut cs,
            &mut sn,
        );
        td[it(j3, j3)] = a;
        td[it(j3, j4)] = b;
        td[it(j4, j3)] = c;
        td[it(j4, j4)] = dd;
        if j3 + 2 <= n {
            rot_in(
                td,
                (n - j3 - 1) as usize,
                (it(j3, j3 + 2), ldt_u),
                (it(j4, j3 + 2), ldt_u),
                cs,
                sn,
            );
        }
        rot_in(
            td,
            (j3 - 1) as usize,
            (it(1, j3), 1),
            (it(1, j4), 1),
            cs,
            sn,
        );
        if wantq {
            rot_in(qd, n as usize, (iq(1, j3), 1), (iq(1, j4), 1), cs, sn);
        }
    }
    Ok(0)
}
