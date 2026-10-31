//! Performs a single small-bulge multi-shift QR sweep.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqr5` is called by [`crate::laqr0`] to perform a single small-bulge
//! multi-shift QR sweep on the active block `H(ktop:kbot, ktop:kbot)` of an
//! upper Hessenberg matrix.
//!
//! # Arguments
//! - `wantt`: `true` if the quasi-triangular Schur factor is being computed
//!   (the sweep is applied to the whole of `H`).
//! - `wantz`: `true` to accumulate the transformations in `Z`.
//! - `kacc22`: `0` update the far-from-diagonal part of `H` with matrix
//!   multiplies in no particular way, `1` use the accumulated `U` of the
//!   near-diagonal bulge, `2` the same with a block-structured product.
//! - `n`: The order of `H`.
//! - `ktop`, `kbot`: The active block.
//! - `nshfts`: The number of simultaneous shifts (even).
//! - `sr`, `si` (real) / `s` (complex): The shifts; reordered in place.
//! - `h`, `ldh`: `[in,out]` the Hessenberg matrix.
//! - `iloz`, `ihiz`, `z`, `ldz`: The rows of `Z` and the matrix `Z`.
//! - `v`, `ldv`: Scratch, `3` by `nshfts/2` (real) or `3` by `nshfts` (complex).
//! - `u`, `ldu`: Scratch, `3*nshfts-3` square.
//! - `nv`, `wv`, `ldwv`: Scratch for `Z`/vertical updates.
//! - `nh`, `wh`, `ldwh`: Scratch for horizontal updates.
//!
//! # Note
//! There are no argument checks in the reference. The arithmetic follows the
//! reference's evaluation order exactly so that the results are comparable bit
//! for bit. `v`, `u`, `wv` and `wh` are scratch in the reference sense, but
//! because they live in the caller's workspace they are updated in place just
//! as the reference does.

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

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::error::Result;
use crate::helpers::blocks::{block, put_block};
use crate::lahr2::Gemm;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::laqr1::{claqr1, dlaqr1, slaqr1, zlaqr1};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::Trans;
use num_core::complex::Complex;

type Laqr1<R> = fn(i32, &FortranArray<R>, i32, R, R, R, R, &mut FortranArray<R>);
type Larfg<R> = fn(i32, &mut R, &mut FortranArray<R>, i32, &mut R);

#[derive(Clone, Copy)]
pub(crate) struct Kit<R: RealScalar> {
    pub safmin: R,
    pub ulp: R,
    pub laqr1: Laqr1<R>,
    pub larfg: Larfg<R>,
    pub gemm: Gemm<R>,
}

macro_rules! laqr5_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $laqr1:ident, $larfg:ident, $gemm:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            kacc22: i32,
            n: i32,
            ktop: i32,
            kbot: i32,
            nshfts: i32,
            sr: &mut FortranArray<$r>,
            si: &mut FortranArray<$r>,
            h: &mut FortranArray<$r>,
            ldh: i32,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$r>,
            ldz: i32,
            v: &mut FortranArray<$r>,
            ldv: i32,
            u: &mut FortranArray<$r>,
            ldu: i32,
            nv: i32,
            wv: &mut FortranArray<$r>,
            ldwv: i32,
            nh: i32,
            wh: &mut FortranArray<$r>,
            ldwh: i32,
        ) -> Result<()> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                laqr1: $laqr1,
                larfg: $larfg,
                gemm: $gemm,
            };
            laqr5(
                wantt, wantz, kacc22, n, ktop, kbot, nshfts, sr, si, h, ldh, iloz, ihiz, z, ldz,
                v, ldv, u, ldu, nv, wv, ldwv, nh, wh, ldwh, &kit,
            )
        }
    };
}

laqr5_wrapper!(
    /// Real Single Precision implementation of `laqr5`
    slaqr5,
    f32,
    slamch,
    slaqr1,
    slarfg,
    sgemm
);
laqr5_wrapper!(
    /// Real Double Precision implementation of `laqr5`
    dlaqr5,
    f64,
    dlamch,
    dlaqr1,
    dlarfg,
    dgemm
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn laqr5<R: RealScalar>(
    wantt: bool,
    wantz: bool,
    kacc22: i32,
    n: i32,
    ktop: i32,
    kbot: i32,
    nshfts: i32,
    sr: &mut FortranArray<R>,
    si: &mut FortranArray<R>,
    h: &mut FortranArray<R>,
    ldh: i32,
    iloz: i32,
    ihiz: i32,
    z: &mut FortranArray<R>,
    ldz: i32,
    v: &mut FortranArray<R>,
    ldv: i32,
    u: &mut FortranArray<R>,
    ldu: i32,
    nv: i32,
    wv: &mut FortranArray<R>,
    ldwv: i32,
    nh: i32,
    wh: &mut FortranArray<R>,
    ldwh: i32,
    kit: &Kit<R>,
) -> Result<()> {
    let (zero, one) = (R::zero(), R::one());
    // ==== If there are no shifts, then there is nothing to do. ====
    if nshfts < 2 {
        return Ok(());
    }
    // ==== If the active block is empty or 1-by-1, then there is nothing to do. ====
    if ktop >= kbot {
        return Ok(());
    }
    let srd = sr.get_data_mut();
    let sid = si.get_data_mut();
    let ix = |i: i32| (i - 1) as usize;

    // ==== Shuffle shifts into pairs of real shifts and pairs of complex
    // conjugate shifts assuming complex conjugate shifts are already
    // adjacent to one another. ====
    let mut i = 1;
    while i <= nshfts - 2 {
        if sid[ix(i)] != -sid[ix(i + 1)] {
            let swap = srd[ix(i)];
            srd[ix(i)] = srd[ix(i + 1)];
            srd[ix(i + 1)] = srd[ix(i + 2)];
            srd[ix(i + 2)] = swap;
            let swap = sid[ix(i)];
            sid[ix(i)] = sid[ix(i + 1)];
            sid[ix(i + 1)] = sid[ix(i + 2)];
            sid[ix(i + 2)] = swap;
        }
        i += 2;
    }

    // ==== NSHFTS is supposed to be even, but if it is odd, then simply
    // reduce it by one. The shuffle above ensures that the dropped shift is
    // real and that the remaining shifts are paired. ====
    let ns = nshfts - nshfts % 2;

    // ==== Machine constants for deflation ====
    let safmin = kit.safmin;
    let ulp = kit.ulp;
    let smlnum = safmin * (R::from(f64::from(n)).expect("n") / ulp);

    // ==== Use accumulated reflections to update far-from-diagonal entries? ====
    let accum = kacc22 == 1 || kacc22 == 2;

    let (ldh_u, ldz_u, ldv_u, ldu_u) = (ldh as usize, ldz as usize, ldv as usize, ldu as usize);
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let iz = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldz_u;
    let iv = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldv_u;
    let iu = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldu_u;
    let hd = h.get_data_mut();
    let zd = z.get_data_mut();
    let vd = v.get_data_mut();
    let ud = u.get_data_mut();

    // ==== clear trash ====
    if ktop + 2 <= kbot {
        hd[ih(ktop + 2, ktop)] = zero;
    }

    // ==== NBMPS = number of 2-shift bulges in the chain ====
    let nbmps = ns / 2;
    // ==== KDU = width of slab ====
    let kdu = 4 * nbmps;

    // `larfg` on the vector at `V(1:nn, m)`: alpha given, tau into V(1,m) and
    // the reflector tail into V(2:nn, m).
    let larfg_v = |vd: &mut [R], alpha: &mut R, m: i32, nn: i32| {
        let mut x = FortranArray::new(
            &(2..=nn).map(|r| vd[iv(r, m)]).collect::<Vec<_>>(),
            &[(nn - 1) as usize],
        );
        let mut tau = zero;
        (kit.larfg)(nn, alpha, &mut x, 1, &mut tau);
        for (q, r) in (2..=nn).enumerate() {
            vd[iv(r, m)] = x.get_data()[q];
        }
        vd[iv(1, m)] = tau;
    };
    // `laqr1` on the `nn x nn` block of H at (r, c) with the two shifts of
    // bulge `m`; returns the first `nn` entries of the vector.
    let laqr1_h = |hd: &[R], nn: i32, r: i32, c: i32, m: i32, sr: &[R], si: &[R]| -> Vec<R> {
        let hb = block(hd, ih(r, c), ldh_u, nn as usize, nn as usize);
        let mut out = FortranArray::new(&[zero; 3], &[3]);
        (kit.laqr1)(
            nn,
            &hb,
            nn,
            sr[ix(2 * m - 1)],
            si[ix(2 * m - 1)],
            sr[ix(2 * m)],
            si[ix(2 * m)],
            &mut out,
        );
        out.get_data()[..nn as usize].to_vec()
    };
    let (srd, sid) = (&*srd, &*sid);

    // ==== Small-bulge deflation test shared by both deflation sites ====
    let deflate_test = |hd: &mut [R], k: i32| {
        if hd[ih(k + 1, k)] != zero {
            let mut tst1 = hd[ih(k, k)].abs() + hd[ih(k + 1, k + 1)].abs();
            if tst1 == zero {
                if k >= ktop + 1 {
                    tst1 = tst1 + hd[ih(k, k - 1)].abs();
                }
                if k >= ktop + 2 {
                    tst1 = tst1 + hd[ih(k, k - 2)].abs();
                }
                if k >= ktop + 3 {
                    tst1 = tst1 + hd[ih(k, k - 3)].abs();
                }
                if k <= kbot - 2 {
                    tst1 = tst1 + hd[ih(k + 2, k + 1)].abs();
                }
                if k <= kbot - 3 {
                    tst1 = tst1 + hd[ih(k + 3, k + 1)].abs();
                }
                if k <= kbot - 4 {
                    tst1 = tst1 + hd[ih(k + 4, k + 1)].abs();
                }
            }
            if hd[ih(k + 1, k)].abs() <= smlnum.gmax(ulp * tst1) {
                let h12 = hd[ih(k + 1, k)].abs().gmax(hd[ih(k, k + 1)].abs());
                let h21 = hd[ih(k + 1, k)].abs().gmin(hd[ih(k, k + 1)].abs());
                let h11 = hd[ih(k + 1, k + 1)]
                    .abs()
                    .max((hd[ih(k, k)] - hd[ih(k + 1, k + 1)]).abs());
                let h22 = hd[ih(k + 1, k + 1)]
                    .abs()
                    .min((hd[ih(k, k)] - hd[ih(k + 1, k + 1)]).abs());
                let scl = h11 + h12;
                let tst2 = h22 * (h11 / scl);
                if tst2 == zero || h21 * (h12 / scl) <= smlnum.gmax(ulp * tst2) {
                    hd[ih(k + 1, k)] = zero;
                }
            }
        }
    };

    // ==== Near-the-diagonal bulge chase. The loop below performs
    // 2*NBMPS bulge chases per sweep. ====
    let mut incol = ktop - 2 * nbmps + 1;
    while incol <= kbot - 2 {
        // ==== JTOP = Index from which updates from the right start. ====
        let mut jtop = if accum {
            ktop.max(incol)
        } else if wantt {
            1
        } else {
            ktop
        };
        let ndcol = incol + kdu;
        if accum {
            // dlaset('ALL', KDU, KDU, ZERO, ONE, U, LDU)
            for c in 1..=kdu {
                for r in 1..=kdu {
                    ud[iu(r, c)] = if r == c { one } else { zero };
                }
            }
        }

        // ==== Near-the-diagonal bulge chase. ====
        for krcol in incol..=(incol + 2 * nbmps - 1).min(kbot - 2) {
            // ==== Bulges number MTOP to MBOT are active double implicit
            // shift bulges. ====
            let mtop = 1.max((ktop - krcol) / 2 + 1);
            let mbot = nbmps.min((kbot - krcol - 1) / 2);
            let m22 = mbot + 1;
            let bmp22 = mbot < nbmps && krcol + 2 * (m22 - 1) == kbot - 2;

            // ==== Generate reflections to chase the chain right one column.
            // (The minimum value of K is KTOP-1.) ====
            if bmp22 {
                // ==== Special case: 2-by-2 reflection at bottom treated
                // separately ====
                let k = krcol + 2 * (m22 - 1);
                let mut beta;
                if k == ktop - 1 {
                    let vv = laqr1_h(hd, 2, k + 1, k + 1, m22, srd, sid);
                    vd[iv(1, m22)] = vv[0];
                    vd[iv(2, m22)] = vv[1];
                    beta = vd[iv(1, m22)];
                    larfg_v(vd, &mut beta, m22, 2);
                } else {
                    beta = hd[ih(k + 1, k)];
                    vd[iv(2, m22)] = hd[ih(k + 2, k)];
                    larfg_v(vd, &mut beta, m22, 2);
                    hd[ih(k + 1, k)] = beta;
                    hd[ih(k + 2, k)] = zero;
                }

                // ==== Perform update from right within computational
                // window. ====
                let t1 = vd[iv(1, m22)];
                let t2 = t1 * vd[iv(2, m22)];
                for j in jtop..=kbot.min(k + 3) {
                    let refsum = hd[ih(j, k + 1)] + vd[iv(2, m22)] * hd[ih(j, k + 2)];
                    hd[ih(j, k + 1)] = hd[ih(j, k + 1)] - refsum * t1;
                    hd[ih(j, k + 2)] = hd[ih(j, k + 2)] - refsum * t2;
                }

                // ==== Perform update from left within computational
                // window. ====
                let jbot = if accum {
                    ndcol.min(kbot)
                } else if wantt {
                    n
                } else {
                    kbot
                };
                let t1 = vd[iv(1, m22)];
                let t2 = t1 * vd[iv(2, m22)];
                for j in k + 1..=jbot {
                    let refsum = hd[ih(k + 1, j)] + vd[iv(2, m22)] * hd[ih(k + 2, j)];
                    hd[ih(k + 1, j)] = hd[ih(k + 1, j)] - refsum * t1;
                    hd[ih(k + 2, j)] = hd[ih(k + 2, j)] - refsum * t2;
                }

                // ==== The following convergence test requires that the
                // tradition small-compared-to-nearby-diagonals criterion and
                // the Ahues & Tisseur (LAWN 122, 1997) criteria both be
                // satisfied. ====
                if k >= ktop {
                    deflate_test(hd, k);
                }

                // ==== Accumulate orthogonal transformations. ====
                if accum {
                    let kms = k - incol;
                    let t1 = vd[iv(1, m22)];
                    let t2 = t1 * vd[iv(2, m22)];
                    for j in 1.max(ktop - incol)..=kdu {
                        let refsum = ud[iu(j, kms + 1)] + vd[iv(2, m22)] * ud[iu(j, kms + 2)];
                        ud[iu(j, kms + 1)] = ud[iu(j, kms + 1)] - refsum * t1;
                        ud[iu(j, kms + 2)] = ud[iu(j, kms + 2)] - refsum * t2;
                    }
                } else if wantz {
                    let t1 = vd[iv(1, m22)];
                    let t2 = t1 * vd[iv(2, m22)];
                    for j in iloz..=ihiz {
                        let refsum = zd[iz(j, k + 1)] + vd[iv(2, m22)] * zd[iz(j, k + 2)];
                        zd[iz(j, k + 1)] = zd[iz(j, k + 1)] - refsum * t1;
                        zd[iz(j, k + 2)] = zd[iz(j, k + 2)] - refsum * t2;
                    }
                }
            }

            // ==== Normal case: Chain of 3-by-3 reflections ====
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m - 1);
                if k == ktop - 1 {
                    let vv = laqr1_h(hd, 3, ktop, ktop, m, srd, sid);
                    for q in 0..3 {
                        vd[iv(q as i32 + 1, m)] = vv[q];
                    }
                    let mut alpha = vd[iv(1, m)];
                    larfg_v(vd, &mut alpha, m, 3);
                } else {
                    // ==== Perform delayed transformation of row below
                    // Mth bulge. Exploit fact that first two elements of row
                    // are actually zero. ====
                    let t1 = vd[iv(1, m)];
                    let t2 = t1 * vd[iv(2, m)];
                    let t3 = t1 * vd[iv(3, m)];
                    let refsum = vd[iv(3, m)] * hd[ih(k + 3, k + 2)];
                    hd[ih(k + 3, k)] = -(refsum * t1);
                    hd[ih(k + 3, k + 1)] = -(refsum * t2);
                    hd[ih(k + 3, k + 2)] = hd[ih(k + 3, k + 2)] - refsum * t3;

                    // ==== Calculate reflection to move Mth bulge one step. ====
                    let mut beta = hd[ih(k + 1, k)];
                    vd[iv(2, m)] = hd[ih(k + 2, k)];
                    vd[iv(3, m)] = hd[ih(k + 3, k)];
                    larfg_v(vd, &mut beta, m, 3);

                    // ==== A Bulge may collapse because of vigilant deflation
                    // or destructive underflow. In the underflow case, try the
                    // two-small-subdiagonals trick to try to reinflate the
                    // bulge. ====
                    if hd[ih(k + 3, k)] != zero
                        || hd[ih(k + 3, k + 1)] != zero
                        || hd[ih(k + 3, k + 2)] == zero
                    {
                        // ==== Typical case: not collapsed (yet). ====
                        hd[ih(k + 1, k)] = beta;
                        hd[ih(k + 2, k)] = zero;
                        hd[ih(k + 3, k)] = zero;
                    } else {
                        // ==== Atypical case: collapsed. Attempt to reintroduce
                        // ignoring H(K+1,K) and H(K+2,K). If the fill resulting
                        // from the new reflector is too large, then abandon it.
                        // Otherwise, use the new one. ====
                        let vt0 = laqr1_h(hd, 3, k + 1, k + 1, m, srd, sid);
                        let mut vt = [vt0[0], vt0[1], vt0[2]];
                        let mut alpha = vt[0];
                        let mut x = FortranArray::new(&[vt[1], vt[2]], &[2]);
                        let mut tau = zero;
                        (kit.larfg)(3, &mut alpha, &mut x, 1, &mut tau);
                        vt = [tau, x.get_data()[0], x.get_data()[1]];
                        let t1 = vt[0];
                        let t2 = t1 * vt[1];
                        let t3 = t1 * vt[2];
                        let refsum = hd[ih(k + 1, k)] + vt[1] * hd[ih(k + 2, k)];

                        if (hd[ih(k + 2, k)] - refsum * t2).abs() + (refsum * t3).abs()
                            > ulp
                                * (hd[ih(k, k)].abs()
                                    + hd[ih(k + 1, k + 1)].abs()
                                    + hd[ih(k + 2, k + 2)].abs())
                        {
                            // ==== Starting a new bulge here would create
                            // non-negligible fill. Use the old one with
                            // trepidation. ====
                            hd[ih(k + 1, k)] = beta;
                            hd[ih(k + 2, k)] = zero;
                            hd[ih(k + 3, k)] = zero;
                        } else {
                            // ==== Starting a new bulge here would create
                            // only negligible fill. Replace the old reflector
                            // with the new one. ====
                            hd[ih(k + 1, k)] = hd[ih(k + 1, k)] - refsum * t1;
                            hd[ih(k + 2, k)] = zero;
                            hd[ih(k + 3, k)] = zero;
                            vd[iv(1, m)] = vt[0];
                            vd[iv(2, m)] = vt[1];
                            vd[iv(3, m)] = vt[2];
                        }
                    }
                }

                // ==== Apply reflection from the right and the first column of
                // update from the left. These updates are required for the
                // vigilant deflation check. We still delay most of the updates
                // from the left for efficiency. ====
                let t1 = vd[iv(1, m)];
                let t2 = t1 * vd[iv(2, m)];
                let t3 = t1 * vd[iv(3, m)];
                for j in jtop..=kbot.min(k + 3) {
                    let refsum = hd[ih(j, k + 1)]
                        + vd[iv(2, m)] * hd[ih(j, k + 2)]
                        + vd[iv(3, m)] * hd[ih(j, k + 3)];
                    hd[ih(j, k + 1)] = hd[ih(j, k + 1)] - refsum * t1;
                    hd[ih(j, k + 2)] = hd[ih(j, k + 2)] - refsum * t2;
                    hd[ih(j, k + 3)] = hd[ih(j, k + 3)] - refsum * t3;
                }
                // ==== Perform update from left for subsequent column. ====
                let refsum = hd[ih(k + 1, k + 1)]
                    + vd[iv(2, m)] * hd[ih(k + 2, k + 1)]
                    + vd[iv(3, m)] * hd[ih(k + 3, k + 1)];
                hd[ih(k + 1, k + 1)] = hd[ih(k + 1, k + 1)] - refsum * t1;
                hd[ih(k + 2, k + 1)] = hd[ih(k + 2, k + 1)] - refsum * t2;
                hd[ih(k + 3, k + 1)] = hd[ih(k + 3, k + 1)] - refsum * t3;

                // ==== The following convergence test requires that the
                // tradition small-compared-to-nearby-diagonals criterion and
                // the Ahues & Tisseur (LAWN 122, 1997) criteria both be
                // satisfied. ====
                if k < ktop {
                    continue;
                }
                deflate_test(hd, k);
            }

            // ==== Multiply H by reflections from the left ====
            let jbot = if accum {
                ndcol.min(kbot)
            } else if wantt {
                n
            } else {
                kbot
            };
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m - 1);
                let t1 = vd[iv(1, m)];
                let t2 = t1 * vd[iv(2, m)];
                let t3 = t1 * vd[iv(3, m)];
                for j in ktop.max(krcol + 2 * m)..=jbot {
                    let refsum = hd[ih(k + 1, j)]
                        + vd[iv(2, m)] * hd[ih(k + 2, j)]
                        + vd[iv(3, m)] * hd[ih(k + 3, j)];
                    hd[ih(k + 1, j)] = hd[ih(k + 1, j)] - refsum * t1;
                    hd[ih(k + 2, j)] = hd[ih(k + 2, j)] - refsum * t2;
                    hd[ih(k + 3, j)] = hd[ih(k + 3, j)] - refsum * t3;
                }
            }

            // ==== Accumulate the reflections into U or Z ====
            if accum {
                // ==== Updates to U: Scan the rows of U ====
                for m in (mtop..=mbot).rev() {
                    let k = krcol + 2 * (m - 1);
                    let kms = k - incol;
                    let mut i2 = 1.max(ktop - incol);
                    i2 = i2.max(kms - (krcol - incol) + 1);
                    let i4 = kdu.min(krcol + 2 * (mbot - 1) - incol + 5);
                    let t1 = vd[iv(1, m)];
                    let t2 = t1 * vd[iv(2, m)];
                    let t3 = t1 * vd[iv(3, m)];
                    for j in i2..=i4 {
                        let refsum = ud[iu(j, kms + 1)]
                            + vd[iv(2, m)] * ud[iu(j, kms + 2)]
                            + vd[iv(3, m)] * ud[iu(j, kms + 3)];
                        ud[iu(j, kms + 1)] = ud[iu(j, kms + 1)] - refsum * t1;
                        ud[iu(j, kms + 2)] = ud[iu(j, kms + 2)] - refsum * t2;
                        ud[iu(j, kms + 3)] = ud[iu(j, kms + 3)] - refsum * t3;
                    }
                }
            } else if wantz {
                for m in (mtop..=mbot).rev() {
                    let k = krcol + 2 * (m - 1);
                    let t1 = vd[iv(1, m)];
                    let t2 = t1 * vd[iv(2, m)];
                    let t3 = t1 * vd[iv(3, m)];
                    for j in iloz..=ihiz {
                        let refsum = zd[iz(j, k + 1)]
                            + vd[iv(2, m)] * zd[iz(j, k + 2)]
                            + vd[iv(3, m)] * zd[iz(j, k + 3)];
                        zd[iz(j, k + 1)] = zd[iz(j, k + 1)] - refsum * t1;
                        zd[iz(j, k + 2)] = zd[iz(j, k + 2)] - refsum * t2;
                        zd[iz(j, k + 3)] = zd[iz(j, k + 3)] - refsum * t3;
                    }
                }
            }
        }

        // ==== Use U (if accumulated) to update far-from-diagonal entries in
        // H. If required, use U to update Z as well. ====
        if accum {
            let jbot;
            if wantt {
                jtop = 1;
                jbot = n;
            } else {
                jtop = ktop;
                jbot = kbot;
            }
            let k1 = 1.max(ktop - incol);
            let nu = (kdu - 0.max(ndcol - kbot)) - k1 + 1;
            let nuu = nu.max(0) as usize;

            // ==== Horizontal Multiply ====
            let mut jcol = ndcol.min(kbot) + 1;
            while jcol <= jbot {
                let jlen = nh.min(jbot - jcol + 1);
                let (um, ldum) = (block(ud, iu(k1, k1), ldu_u, nuu, nuu), nu.max(1));
                let (hm, ldhm) = (
                    block(hd, ih(incol + k1, jcol), ldh_u, nuu, jlen as usize),
                    nu.max(1),
                );
                let mut whm = FortranArray::new(
                    &vec![zero; nuu.max(1) * (jlen as usize).max(1)],
                    &[nuu.max(1), (jlen as usize).max(1)],
                );
                (kit.gemm)(
                    Trans::ConjugateTranspose,
                    Trans::NoTranspose,
                    nu,
                    jlen,
                    nu,
                    one,
                    &um,
                    ldum,
                    &hm,
                    ldhm,
                    zero,
                    &mut whm,
                    nu.max(1),
                )?;
                // Store into WH (ldwh) as the reference does, then copy to H.
                {
                    let whd = wh.get_data_mut();
                    for c in 0..jlen as usize {
                        for r in 0..nuu {
                            whd[r + c * ldwh as usize] = whm.get_data()[r + c * nuu.max(1)];
                        }
                    }
                }
                if nuu > 0 {
                    let tmp = block(wh.get_data(), 0, ldwh as usize, nuu, jlen as usize);
                    put_block(hd, ih(incol + k1, jcol), ldh_u, nuu, jlen as usize, &tmp);
                }
                jcol += nh;
            }

            // ==== Vertical multiply ====
            let mut jrow = jtop;
            while jrow <= ktop.max(incol) - 1 {
                let jlen = nv.min(ktop.max(incol) - jrow);
                vertical_multiply(
                    kit,
                    hd,
                    ih(jrow, incol + k1),
                    ldh_u,
                    ud,
                    iu(k1, k1),
                    ldu_u,
                    nuu,
                    jlen as usize,
                    wv,
                    ldwv as usize,
                )?;
                jrow += nv;
            }

            // ==== Z multiply (also vertical) ====
            if wantz {
                let mut jrow = iloz;
                while jrow <= ihiz {
                    let jlen = nv.min(ihiz - jrow + 1);
                    vertical_multiply(
                        kit,
                        zd,
                        iz(jrow, incol + k1),
                        ldz_u,
                        ud,
                        iu(k1, k1),
                        ldu_u,
                        nuu,
                        jlen as usize,
                        wv,
                        ldwv as usize,
                    )?;
                    jrow += nv;
                }
            }
        }
        incol += 2 * nbmps;
    }
    Ok(())
}

/// `WV := X(jrow.., cols) * U(k1.., k1..)` (a `jlen x nu` block times the
/// `nu x nu` block of `U`) followed by the copy back into `X`, with `WV` left
/// holding the product as in the reference.
#[allow(clippy::too_many_arguments)]
fn vertical_multiply<R: RealScalar>(
    kit: &Kit<R>,
    xd: &mut [R],
    xoff: usize,
    ldx: usize,
    ud: &[R],
    uoff: usize,
    ldu: usize,
    nu: usize,
    jlen: usize,
    wv: &mut FortranArray<R>,
    ldwv: usize,
) -> Result<()> {
    let (zero, one) = (R::zero(), R::one());
    let xm = block(xd, xoff, ldx, jlen, nu);
    let um = block(ud, uoff, ldu, nu, nu);
    let mut prod = FortranArray::new(
        &vec![zero; jlen.max(1) * nu.max(1)],
        &[jlen.max(1), nu.max(1)],
    );
    (kit.gemm)(
        Trans::NoTranspose,
        Trans::NoTranspose,
        i32::try_from(jlen).unwrap_or(0),
        i32::try_from(nu).unwrap_or(0),
        i32::try_from(nu).unwrap_or(0),
        one,
        &xm,
        i32::try_from(jlen.max(1)).unwrap_or(1),
        &um,
        i32::try_from(nu.max(1)).unwrap_or(1),
        zero,
        &mut prod,
        i32::try_from(jlen.max(1)).unwrap_or(1),
    )?;
    {
        let wvd = wv.get_data_mut();
        for c in 0..nu {
            for r in 0..jlen {
                wvd[r + c * ldwv] = prod.get_data()[r + c * jlen.max(1)];
            }
        }
    }
    if jlen > 0 && nu > 0 {
        let tmp = block(wv.get_data(), 0, ldwv, jlen, nu);
        put_block(xd, xoff, ldx, jlen, nu, &tmp);
    }
    Ok(())
}

// ---------------------------------------------------------------- complex ---

type Laqr1C<T> = fn(i32, &FortranArray<T>, i32, T, T, &mut FortranArray<T>);

#[derive(Clone, Copy)]
pub(crate) struct CKit<T: Number, R: RealScalar> {
    pub safmin: R,
    pub ulp: R,
    pub laqr1: Laqr1C<T>,
    pub larfg: Larfg<T>,
    pub gemm: Gemm<T>,
}

macro_rules! claqr5_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lam:ident, $laqr1:ident, $larfg:ident, $gemm:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            kacc22: i32,
            n: i32,
            ktop: i32,
            kbot: i32,
            nshfts: i32,
            s: &FortranArray<$t>,
            h: &mut FortranArray<$t>,
            ldh: i32,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
            v: &mut FortranArray<$t>,
            ldv: i32,
            u: &mut FortranArray<$t>,
            ldu: i32,
            nv: i32,
            wv: &mut FortranArray<$t>,
            ldwv: i32,
            nh: i32,
            wh: &mut FortranArray<$t>,
            ldwh: i32,
        ) -> Result<()> {
            let kit = CKit::<$t, $r> {
                safmin: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                laqr1: $laqr1,
                larfg: $larfg,
                gemm: $gemm,
            };
            laqr5_complex(
                wantt, wantz, kacc22, n, ktop, kbot, nshfts, s, h, ldh, iloz, ihiz, z, ldz, v,
                ldv, u, ldu, nv, wv, ldwv, nh, wh, ldwh, &kit,
            )
        }
    };
}

claqr5_wrapper!(
    /// Complex Single Precision implementation of `laqr5`
    claqr5,
    Complex<f32>,
    f32,
    slamch,
    claqr1,
    clarfg,
    cgemm
);
claqr5_wrapper!(
    /// Complex Double Precision implementation of `laqr5`
    zlaqr5,
    Complex<f64>,
    f64,
    dlamch,
    zlaqr1,
    zlarfg,
    zgemm
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn laqr5_complex<
    T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>,
    R: RealScalar,
>(
    wantt: bool,
    wantz: bool,
    kacc22: i32,
    n: i32,
    ktop: i32,
    kbot: i32,
    nshfts: i32,
    s: &FortranArray<T>,
    h: &mut FortranArray<T>,
    ldh: i32,
    iloz: i32,
    ihiz: i32,
    z: &mut FortranArray<T>,
    ldz: i32,
    v: &mut FortranArray<T>,
    ldv: i32,
    u: &mut FortranArray<T>,
    ldu: i32,
    nv: i32,
    wv: &mut FortranArray<T>,
    ldwv: i32,
    nh: i32,
    wh: &mut FortranArray<T>,
    ldwh: i32,
    kit: &CKit<T, R>,
) -> Result<()> {
    let (zero, one) = (T::zero(), T::one());
    let (rzero, rone) = (R::zero(), R::one());
    let _ = rone;
    if nshfts < 2 || ktop >= kbot {
        return Ok(());
    }
    let ns = nshfts - nshfts % 2;
    let ulp = kit.ulp;
    let smlnum = kit.safmin * (R::from(f64::from(n)).expect("n") / ulp);
    let accum = kacc22 == 1 || kacc22 == 2;
    let cabs1 = |x: T| x.abs1();

    let (ldh_u, ldz_u, ldv_u, ldu_u) = (ldh as usize, ldz as usize, ldv as usize, ldu as usize);
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let iz = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldz_u;
    let iv = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldv_u;
    let iu = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldu_u;
    let sd = s.get_data();
    let hd = h.get_data_mut();
    let zd = z.get_data_mut();
    let vd = v.get_data_mut();
    let ud = u.get_data_mut();
    let six = |i: i32| (i - 1) as usize;

    if ktop + 2 <= kbot {
        hd[ih(ktop + 2, ktop)] = zero;
    }
    let nbmps = ns / 2;
    let kdu = 4 * nbmps;

    let larfg_v = |vd: &mut [T], alpha: &mut T, m: i32, nn: i32| {
        let mut x = FortranArray::new(
            &(2..=nn).map(|r| vd[iv(r, m)]).collect::<Vec<_>>(),
            &[(nn - 1) as usize],
        );
        let mut tau = zero;
        (kit.larfg)(nn, alpha, &mut x, 1, &mut tau);
        for (q, r) in (2..=nn).enumerate() {
            vd[iv(r, m)] = x.get_data()[q];
        }
        vd[iv(1, m)] = tau;
    };
    let laqr1_h = |hd: &[T], nn: i32, r: i32, c: i32, m: i32| -> Vec<T> {
        let hb = block(hd, ih(r, c), ldh_u, nn as usize, nn as usize);
        let mut out = FortranArray::new(&[zero; 3], &[3]);
        (kit.laqr1)(nn, &hb, nn, sd[six(2 * m - 1)], sd[six(2 * m)], &mut out);
        out.get_data()[..nn as usize].to_vec()
    };
    let deflate_test = |hd: &mut [T], k: i32| {
        if hd[ih(k + 1, k)] != zero {
            let mut tst1 = cabs1(hd[ih(k, k)]) + cabs1(hd[ih(k + 1, k + 1)]);
            if tst1 == rzero {
                if k >= ktop + 1 {
                    tst1 = tst1 + cabs1(hd[ih(k, k - 1)]);
                }
                if k >= ktop + 2 {
                    tst1 = tst1 + cabs1(hd[ih(k, k - 2)]);
                }
                if k >= ktop + 3 {
                    tst1 = tst1 + cabs1(hd[ih(k, k - 3)]);
                }
                if k <= kbot - 2 {
                    tst1 = tst1 + cabs1(hd[ih(k + 2, k + 1)]);
                }
                if k <= kbot - 3 {
                    tst1 = tst1 + cabs1(hd[ih(k + 3, k + 1)]);
                }
                if k <= kbot - 4 {
                    tst1 = tst1 + cabs1(hd[ih(k + 4, k + 1)]);
                }
            }
            if cabs1(hd[ih(k + 1, k)]) <= smlnum.gmax(ulp * tst1) {
                let h12 = cabs1(hd[ih(k + 1, k)]).max(cabs1(hd[ih(k, k + 1)]));
                let h21 = cabs1(hd[ih(k + 1, k)]).min(cabs1(hd[ih(k, k + 1)]));
                let h11 =
                    cabs1(hd[ih(k + 1, k + 1)]).max(cabs1(hd[ih(k, k)] - hd[ih(k + 1, k + 1)]));
                let h22 =
                    cabs1(hd[ih(k + 1, k + 1)]).min(cabs1(hd[ih(k, k)] - hd[ih(k + 1, k + 1)]));
                let scl = h11 + h12;
                let tst2 = h22 * (h11 / scl);
                if tst2 == rzero || h21 * (h12 / scl) <= smlnum.gmax(ulp * tst2) {
                    hd[ih(k + 1, k)] = zero;
                }
            }
        }
    };

    let mut incol = ktop - 2 * nbmps + 1;
    while incol <= kbot - 2 {
        let mut jtop = if accum {
            ktop.max(incol)
        } else if wantt {
            1
        } else {
            ktop
        };
        let ndcol = incol + kdu;
        if accum {
            for c in 1..=kdu {
                for r in 1..=kdu {
                    ud[iu(r, c)] = if r == c { one } else { zero };
                }
            }
        }
        for krcol in incol..=(incol + 2 * nbmps - 1).min(kbot - 2) {
            let mtop = 1.max((ktop - krcol) / 2 + 1);
            let mbot = nbmps.min((kbot - krcol - 1) / 2);
            let m22 = mbot + 1;
            let bmp22 = mbot < nbmps && krcol + 2 * (m22 - 1) == kbot - 2;

            if bmp22 {
                // ==== Special case: 2-by-2 reflection at bottom treated
                // separately ====
                let k = krcol + 2 * (m22 - 1);
                let mut beta;
                if k == ktop - 1 {
                    let vv = laqr1_h(hd, 2, k + 1, k + 1, m22);
                    vd[iv(1, m22)] = vv[0];
                    vd[iv(2, m22)] = vv[1];
                    beta = vd[iv(1, m22)];
                    larfg_v(vd, &mut beta, m22, 2);
                } else {
                    beta = hd[ih(k + 1, k)];
                    vd[iv(2, m22)] = hd[ih(k + 2, k)];
                    larfg_v(vd, &mut beta, m22, 2);
                    hd[ih(k + 1, k)] = beta;
                    hd[ih(k + 2, k)] = zero;
                }
                let t1 = vd[iv(1, m22)];
                let t2 = t1 * vd[iv(2, m22)].conjugate();
                for j in jtop..=kbot.min(k + 3) {
                    let refsum = hd[ih(j, k + 1)] + vd[iv(2, m22)] * hd[ih(j, k + 2)];
                    hd[ih(j, k + 1)] = hd[ih(j, k + 1)] - refsum * t1;
                    hd[ih(j, k + 2)] = hd[ih(j, k + 2)] - refsum * t2;
                }
                let jbot = if accum {
                    ndcol.min(kbot)
                } else if wantt {
                    n
                } else {
                    kbot
                };
                let t1 = vd[iv(1, m22)].conjugate();
                let t2 = t1 * vd[iv(2, m22)];
                for j in k + 1..=jbot {
                    let refsum = hd[ih(k + 1, j)] + vd[iv(2, m22)].conjugate() * hd[ih(k + 2, j)];
                    hd[ih(k + 1, j)] = hd[ih(k + 1, j)] - refsum * t1;
                    hd[ih(k + 2, j)] = hd[ih(k + 2, j)] - refsum * t2;
                }
                if k >= ktop {
                    deflate_test(hd, k);
                }
                if accum {
                    let kms = k - incol;
                    for j in 1.max(ktop - incol)..=kdu {
                        let refsum = vd[iv(1, m22)]
                            * (ud[iu(j, kms + 1)] + vd[iv(2, m22)] * ud[iu(j, kms + 2)]);
                        ud[iu(j, kms + 1)] = ud[iu(j, kms + 1)] - refsum;
                        ud[iu(j, kms + 2)] =
                            ud[iu(j, kms + 2)] - refsum * vd[iv(2, m22)].conjugate();
                    }
                } else if wantz {
                    for j in iloz..=ihiz {
                        let refsum =
                            vd[iv(1, m22)] * (zd[iz(j, k + 1)] + vd[iv(2, m22)] * zd[iz(j, k + 2)]);
                        zd[iz(j, k + 1)] = zd[iz(j, k + 1)] - refsum;
                        zd[iz(j, k + 2)] = zd[iz(j, k + 2)] - refsum * vd[iv(2, m22)].conjugate();
                    }
                }
            }

            // ==== Normal case: Chain of 3-by-3 reflections ====
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m - 1);
                if k == ktop - 1 {
                    let vv = laqr1_h(hd, 3, ktop, ktop, m);
                    for q in 0..3 {
                        vd[iv(q as i32 + 1, m)] = vv[q];
                    }
                    let mut alpha = vd[iv(1, m)];
                    larfg_v(vd, &mut alpha, m, 3);
                } else {
                    let t1 = vd[iv(1, m)];
                    let t2 = t1 * vd[iv(2, m)].conjugate();
                    let t3 = t1 * vd[iv(3, m)].conjugate();
                    let refsum = vd[iv(3, m)] * hd[ih(k + 3, k + 2)];
                    hd[ih(k + 3, k)] = -(refsum * t1);
                    hd[ih(k + 3, k + 1)] = -(refsum * t2);
                    hd[ih(k + 3, k + 2)] = hd[ih(k + 3, k + 2)] - refsum * t3;

                    let mut beta = hd[ih(k + 1, k)];
                    vd[iv(2, m)] = hd[ih(k + 2, k)];
                    vd[iv(3, m)] = hd[ih(k + 3, k)];
                    larfg_v(vd, &mut beta, m, 3);

                    if hd[ih(k + 3, k)] != zero
                        || hd[ih(k + 3, k + 1)] != zero
                        || hd[ih(k + 3, k + 2)] == zero
                    {
                        hd[ih(k + 1, k)] = beta;
                        hd[ih(k + 2, k)] = zero;
                        hd[ih(k + 3, k)] = zero;
                    } else {
                        let vt0 = laqr1_h(hd, 3, k + 1, k + 1, m);
                        let mut alpha = vt0[0];
                        let mut x = FortranArray::new(&[vt0[1], vt0[2]], &[2]);
                        let mut tau = zero;
                        (kit.larfg)(3, &mut alpha, &mut x, 1, &mut tau);
                        let vt = [tau, x.get_data()[0], x.get_data()[1]];
                        let t1 = vt[0].conjugate();
                        let t2 = t1 * vt[1];
                        let t3 = t1 * vt[2];
                        let refsum = hd[ih(k + 1, k)] + vt[1].conjugate() * hd[ih(k + 2, k)];
                        if cabs1(hd[ih(k + 2, k)] - refsum * t2) + cabs1(refsum * t3)
                            > ulp
                                * (cabs1(hd[ih(k, k)])
                                    + cabs1(hd[ih(k + 1, k + 1)])
                                    + cabs1(hd[ih(k + 2, k + 2)]))
                        {
                            hd[ih(k + 1, k)] = beta;
                            hd[ih(k + 2, k)] = zero;
                            hd[ih(k + 3, k)] = zero;
                        } else {
                            hd[ih(k + 1, k)] = hd[ih(k + 1, k)] - refsum * t1;
                            hd[ih(k + 2, k)] = zero;
                            hd[ih(k + 3, k)] = zero;
                            vd[iv(1, m)] = vt[0];
                            vd[iv(2, m)] = vt[1];
                            vd[iv(3, m)] = vt[2];
                        }
                    }
                }

                // ==== Apply reflection from the right and the first column of
                // update from the left. ====
                let t1 = vd[iv(1, m)];
                let t2 = t1 * vd[iv(2, m)].conjugate();
                let t3 = t1 * vd[iv(3, m)].conjugate();
                for j in jtop..=kbot.min(k + 3) {
                    let refsum = hd[ih(j, k + 1)]
                        + vd[iv(2, m)] * hd[ih(j, k + 2)]
                        + vd[iv(3, m)] * hd[ih(j, k + 3)];
                    hd[ih(j, k + 1)] = hd[ih(j, k + 1)] - refsum * t1;
                    hd[ih(j, k + 2)] = hd[ih(j, k + 2)] - refsum * t2;
                    hd[ih(j, k + 3)] = hd[ih(j, k + 3)] - refsum * t3;
                }
                let t1 = vd[iv(1, m)].conjugate();
                let t2 = t1 * vd[iv(2, m)];
                let t3 = t1 * vd[iv(3, m)];
                let refsum = hd[ih(k + 1, k + 1)]
                    + vd[iv(2, m)].conjugate() * hd[ih(k + 2, k + 1)]
                    + vd[iv(3, m)].conjugate() * hd[ih(k + 3, k + 1)];
                hd[ih(k + 1, k + 1)] = hd[ih(k + 1, k + 1)] - refsum * t1;
                hd[ih(k + 2, k + 1)] = hd[ih(k + 2, k + 1)] - refsum * t2;
                hd[ih(k + 3, k + 1)] = hd[ih(k + 3, k + 1)] - refsum * t3;

                if k < ktop {
                    continue;
                }
                deflate_test(hd, k);
            }

            // ==== Multiply H by reflections from the left ====
            let jbot = if accum {
                ndcol.min(kbot)
            } else if wantt {
                n
            } else {
                kbot
            };
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m - 1);
                let t1 = vd[iv(1, m)].conjugate();
                let t2 = t1 * vd[iv(2, m)];
                let t3 = t1 * vd[iv(3, m)];
                for j in ktop.max(krcol + 2 * m)..=jbot {
                    let refsum = hd[ih(k + 1, j)]
                        + vd[iv(2, m)].conjugate() * hd[ih(k + 2, j)]
                        + vd[iv(3, m)].conjugate() * hd[ih(k + 3, j)];
                    hd[ih(k + 1, j)] = hd[ih(k + 1, j)] - refsum * t1;
                    hd[ih(k + 2, j)] = hd[ih(k + 2, j)] - refsum * t2;
                    hd[ih(k + 3, j)] = hd[ih(k + 3, j)] - refsum * t3;
                }
            }

            // ==== Accumulate the reflections into U or Z ====
            if accum {
                for m in (mtop..=mbot).rev() {
                    let k = krcol + 2 * (m - 1);
                    let kms = k - incol;
                    let mut i2 = 1.max(ktop - incol);
                    i2 = i2.max(kms - (krcol - incol) + 1);
                    let i4 = kdu.min(krcol + 2 * (mbot - 1) - incol + 5);
                    let t1 = vd[iv(1, m)];
                    let t2 = t1 * vd[iv(2, m)].conjugate();
                    let t3 = t1 * vd[iv(3, m)].conjugate();
                    for j in i2..=i4 {
                        let refsum = ud[iu(j, kms + 1)]
                            + vd[iv(2, m)] * ud[iu(j, kms + 2)]
                            + vd[iv(3, m)] * ud[iu(j, kms + 3)];
                        ud[iu(j, kms + 1)] = ud[iu(j, kms + 1)] - refsum * t1;
                        ud[iu(j, kms + 2)] = ud[iu(j, kms + 2)] - refsum * t2;
                        ud[iu(j, kms + 3)] = ud[iu(j, kms + 3)] - refsum * t3;
                    }
                }
            } else if wantz {
                for m in (mtop..=mbot).rev() {
                    let k = krcol + 2 * (m - 1);
                    let t1 = vd[iv(1, m)];
                    let t2 = t1 * vd[iv(2, m)].conjugate();
                    let t3 = t1 * vd[iv(3, m)].conjugate();
                    for j in iloz..=ihiz {
                        let refsum = zd[iz(j, k + 1)]
                            + vd[iv(2, m)] * zd[iz(j, k + 2)]
                            + vd[iv(3, m)] * zd[iz(j, k + 3)];
                        zd[iz(j, k + 1)] = zd[iz(j, k + 1)] - refsum * t1;
                        zd[iz(j, k + 2)] = zd[iz(j, k + 2)] - refsum * t2;
                        zd[iz(j, k + 3)] = zd[iz(j, k + 3)] - refsum * t3;
                    }
                }
            }
        }

        // ==== Use U (if accumulated) to update far-from-diagonal entries in
        // H. If required, use U to update Z as well. ====
        if accum {
            let jbot;
            if wantt {
                jtop = 1;
                jbot = n;
            } else {
                jtop = ktop;
                jbot = kbot;
            }
            let k1 = 1.max(ktop - incol);
            let nu = (kdu - 0.max(ndcol - kbot)) - k1 + 1;
            let nuu = nu.max(0) as usize;
            let mut jcol = ndcol.min(kbot) + 1;
            while jcol <= jbot {
                let jlen = nh.min(jbot - jcol + 1);
                let um = block(ud, iu(k1, k1), ldu_u, nuu, nuu);
                let hm = block(hd, ih(incol + k1, jcol), ldh_u, nuu, jlen as usize);
                let mut whm = FortranArray::new(
                    &vec![zero; nuu.max(1) * (jlen as usize).max(1)],
                    &[nuu.max(1), (jlen as usize).max(1)],
                );
                (kit.gemm)(
                    Trans::ConjugateTranspose,
                    Trans::NoTranspose,
                    nu,
                    jlen,
                    nu,
                    one,
                    &um,
                    nu.max(1),
                    &hm,
                    nu.max(1),
                    zero,
                    &mut whm,
                    nu.max(1),
                )?;
                {
                    let whd = wh.get_data_mut();
                    for c in 0..jlen as usize {
                        for r in 0..nuu {
                            whd[r + c * ldwh as usize] = whm.get_data()[r + c * nuu.max(1)];
                        }
                    }
                }
                if nuu > 0 {
                    let tmp = block(wh.get_data(), 0, ldwh as usize, nuu, jlen as usize);
                    put_block(hd, ih(incol + k1, jcol), ldh_u, nuu, jlen as usize, &tmp);
                }
                jcol += nh;
            }
            let mut jrow = jtop;
            while jrow <= ktop.max(incol) - 1 {
                let jlen = nv.min(ktop.max(incol) - jrow);
                vertical_multiply_c(
                    kit,
                    hd,
                    ih(jrow, incol + k1),
                    ldh_u,
                    ud,
                    iu(k1, k1),
                    ldu_u,
                    nuu,
                    jlen as usize,
                    wv,
                    ldwv as usize,
                )?;
                jrow += nv;
            }
            if wantz {
                let mut jrow = iloz;
                while jrow <= ihiz {
                    let jlen = nv.min(ihiz - jrow + 1);
                    vertical_multiply_c(
                        kit,
                        zd,
                        iz(jrow, incol + k1),
                        ldz_u,
                        ud,
                        iu(k1, k1),
                        ldu_u,
                        nuu,
                        jlen as usize,
                        wv,
                        ldwv as usize,
                    )?;
                    jrow += nv;
                }
            }
        }
        incol += 2 * nbmps;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn vertical_multiply_c<T: Scalar<Real = R> + Number, R: RealScalar>(
    kit: &CKit<T, R>,
    xd: &mut [T],
    xoff: usize,
    ldx: usize,
    ud: &[T],
    uoff: usize,
    ldu: usize,
    nu: usize,
    jlen: usize,
    wv: &mut FortranArray<T>,
    ldwv: usize,
) -> Result<()> {
    let (zero, one) = (T::zero(), T::one());
    let xm = block(xd, xoff, ldx, jlen, nu);
    let um = block(ud, uoff, ldu, nu, nu);
    let mut prod = FortranArray::new(
        &vec![zero; jlen.max(1) * nu.max(1)],
        &[jlen.max(1), nu.max(1)],
    );
    (kit.gemm)(
        Trans::NoTranspose,
        Trans::NoTranspose,
        i32::try_from(jlen).unwrap_or(0),
        i32::try_from(nu).unwrap_or(0),
        i32::try_from(nu).unwrap_or(0),
        one,
        &xm,
        i32::try_from(jlen.max(1)).unwrap_or(1),
        &um,
        i32::try_from(nu.max(1)).unwrap_or(1),
        zero,
        &mut prod,
        i32::try_from(jlen.max(1)).unwrap_or(1),
    )?;
    {
        let wvd = wv.get_data_mut();
        for c in 0..nu {
            for r in 0..jlen {
                wvd[r + c * ldwv] = prod.get_data()[r + c * jlen.max(1)];
            }
        }
    }
    if jlen > 0 && nu > 0 {
        let tmp = block(wv.get_data(), 0, ldwv, jlen, nu);
        put_block(xd, xoff, ldx, jlen, nu, &tmp);
    }
    Ok(())
}
