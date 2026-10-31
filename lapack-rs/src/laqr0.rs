//! Computes the eigenvalues of a Hessenberg matrix and optionally the
//! matrices from the Schur decomposition, using the multi-shift QR
//! algorithm with aggressive early deflation (`laqr0` and `laqr4`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqr0` computes the eigenvalues of a Hessenberg matrix `H` and,
//! optionally, the matrices `T` and `Z` from the Schur decomposition
//! `H = Z T Zᵀ`, where `T` is an upper quasi-triangular matrix (the Schur
//! form), and `Z` is the orthogonal matrix of Schur vectors. It uses
//! [`crate::laqr3`]'s aggressive early deflation and [`crate::laqr5`]'s
//! multishift sweeps. `laqr4` is the same algorithm using
//! [`crate::laqr2`] (so that the aggressive early deflation does not recurse
//! into `laqr4` itself) and [`crate::lahqr`] for the small shift problems.
//!
//! # Arguments
//! - `wantt`, `wantz`: Whether the Schur form `T` / the Schur vectors `Z`
//!   are computed.
//! - `n`: The order of `H`.
//! - `ilo`, `ihi`: `H` is assumed to be already upper triangular in rows and
//!   columns `ihi+1:n` and, if `ilo > 1`, `H(ilo, ilo-1) = 0`.
//! - `h`, `ldh`: `[in,out]` the Hessenberg matrix.
//! - `wr`, `wi`: The computed eigenvalues of `H(ilo:ihi, ilo:ihi)`.
//! - `iloz`, `ihiz`, `z`, `ldz`: The rows of `Z` and the matrix `Z`.
//! - `work`: Workspace; its length plays the reference's `LWORK` (at least
//!   `max(1, n)` is recommended; see [`dlaqr0_work_size`]).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0` if the algorithm failed to
//! converge (`wr(i+1:ihi)`, `wi(i+1:ihi)` hold the converged eigenvalues).
//!
//! # Note
//! There are no argument checks in the reference. The `v`, `t` and `wv`
//! scratch arrays passed down to [`crate::laqr3`] and [`crate::laqr5`] are
//! windows into the lower left corner of `H` (below the subdiagonal);
//! they are copied out and back so the corner of `H` receives exactly the
//! scratch values the reference leaves there.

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
use crate::helpers::complex_math::csqrt;
use crate::ilaenv::ilaenv;
use crate::lahqr::{clahqr, dlahqr, slahqr, zlahqr};
use crate::lanv2::{dlanv2, slanv2};
use crate::laqr2::{
    claqr2, claqr2_work_size, claqr3, claqr3_work_size, dlaqr2, dlaqr2_work_size, dlaqr3,
    dlaqr3_work_size, slaqr2, slaqr2_work_size, slaqr3, slaqr3_work_size, zlaqr2, zlaqr2_work_size,
    zlaqr3, zlaqr3_work_size,
};
use crate::laqr5::{claqr5, dlaqr5, slaqr5, zlaqr5};
use num_core::complex::Complex;

type Fa<R> = FortranArray<R>;
type Aed<R> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    &mut i32,
    &mut i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
) -> Result<()>;
type Lahqr<R> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    i32,
    i32,
    &mut Fa<R>,
    i32,
) -> Result<i32>;
type Qr4<R> = crate::laqr2::Lahqr13<R>;
type Laqr5<R> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    i32,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<R>,
    i32,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
    i32,
    &mut Fa<R>,
    i32,
    i32,
    &mut Fa<R>,
    i32,
    i32,
    &mut Fa<R>,
    i32,
) -> Result<()>;
type Lanv2<R> = fn(&mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R);

#[derive(Clone, Copy)]
struct Kit<R: RealScalar> {
    /// `"DLAQR0"`/`"DLAQR4"` (the name `ilaenv` is asked about).
    name: &'static str,
    aed: Aed<R>,
    aed_ws: fn(i32, i32, i32) -> i32,
    lahqr: Lahqr<R>,
    /// `laqr0` calls `laqr4` for large shift problems; `laqr4` uses `lahqr`.
    qr4: Option<Qr4<R>>,
    laqr5: Laqr5<R>,
    lanv2: Lanv2<R>,
}

macro_rules! laqr0_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $r:ty, $nm:literal, $aed:ident, $aed_ws:ident,
     $lahqr:ident, $qr4:expr, $laqr5:ident, $lanv2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            h: &mut FortranArray<$r>,
            ldh: i32,
            wr: &mut FortranArray<$r>,
            wi: &mut FortranArray<$r>,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$r>,
            ldz: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                name: $nm,
                aed: $aed,
                aed_ws: $aed_ws,
                lahqr: $lahqr,
                qr4: $qr4,
                laqr5: $laqr5,
                lanv2: $lanv2,
            };
            laqr0(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz, ihiz, z, ldz, work, &kit)
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(n: i32, ilo: i32, ihi: i32, wantt: bool, wantz: bool) -> i32 {
            let kit = Kit::<$r> {
                name: $nm,
                aed: $aed,
                aed_ws: $aed_ws,
                lahqr: $lahqr,
                qr4: $qr4,
                laqr5: $laqr5,
                lanv2: $lanv2,
            };
            query(&kit, wantt, wantz, n, ilo, ihi).0
        }
    };
}

laqr0_api!(
    /// Real Single Precision implementation of `laqr0`
    slaqr0,
    slaqr0_work_size,
    f32,
    "SLAQR0",
    slaqr3,
    slaqr3_work_size,
    slahqr,
    Some(slaqr4),
    slaqr5,
    slanv2
);
laqr0_api!(
    /// Real Double Precision implementation of `laqr0`
    dlaqr0,
    dlaqr0_work_size,
    f64,
    "DLAQR0",
    dlaqr3,
    dlaqr3_work_size,
    dlahqr,
    Some(dlaqr4),
    dlaqr5,
    dlanv2
);
laqr0_api!(
    /// Real Single Precision implementation of `laqr4`
    slaqr4,
    slaqr4_work_size,
    f32,
    "SLAQR4",
    slaqr2,
    slaqr2_work_size,
    slahqr,
    None,
    slaqr5,
    slanv2
);
laqr0_api!(
    /// Real Double Precision implementation of `laqr4`
    dlaqr4,
    dlaqr4_work_size,
    f64,
    "DLAQR4",
    dlaqr2,
    dlaqr2_work_size,
    dlahqr,
    None,
    dlaqr5,
    dlanv2
);

const NTINY: i32 = 15;
const KEXNW: i32 = 5;
const KEXSH: i32 = 6;

fn jbcmpz(wantt: bool, wantz: bool) -> String {
    format!(
        "{}{}",
        if wantt { 'S' } else { 'E' },
        if wantz { 'V' } else { 'N' }
    )
}

/// The workspace query: `(lwkopt, nwr, nsr)`.
fn query<R: RealScalar>(
    kit: &Kit<R>,
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
) -> (i32, i32, i32) {
    if n == 0 || n <= NTINY {
        return (1, 0, 0);
    }
    let opts = jbcmpz(wantt, wantz);
    let mut nwr = ilaenv(13, kit.name, &opts, n, ilo, ihi, 0);
    nwr = 2.max(nwr);
    nwr = (ihi - ilo + 1).min((n - 1) / 3).min(nwr);
    let mut nsr = ilaenv(15, kit.name, &opts, n, ilo, ihi, 0);
    nsr = nsr.min((n - 3) / 6).min(ihi - ilo);
    nsr = 2.max(nsr - nsr % 2);
    let lws = (kit.aed_ws)(ilo, ihi, nwr + 1);
    ((3 * nsr / 2).max(lws), nwr, nsr)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn laqr0<R: RealScalar>(
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut Fa<R>,
    ldh: i32,
    wr: &mut Fa<R>,
    wi: &mut Fa<R>,
    iloz: i32,
    ihiz: i32,
    z: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let as_r = |x: i32| R::from(f64::from(x)).expect("an i32 fits every Float");
    let wilk1 = R::from(0.75_f64).expect("0.75");
    let wilk2 = R::from(-0.4375_f64).expect("-0.4375");
    let lwork = work.get_data().len() as i32;
    let ldh_u = ldh as usize;
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let ix = |i: i32| (i - 1) as usize;
    let mut info = 0;

    // ==== Quick return for N = 0: nothing to do. ====
    if n == 0 {
        work.get_data_mut()[0] = one;
        return Ok(0);
    }

    let lwkopt;
    if n <= NTINY {
        // ==== Tiny matrices must use DLAHQR. ====
        lwkopt = 1;
        info = (kit.lahqr)(
            wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz, ihiz, z, ldz,
        )?;
    } else {
        // ==== Use small bulge multi-shift QR with aggressive early
        // deflation on larger-than-tiny matrices. ====
        let opts = jbcmpz(wantt, wantz);
        let (lw, nwr, nsr) = query(kit, wantt, wantz, n, ilo, ihi);
        lwkopt = lw;

        // ==== NMIN = Size of the matrices below which DLAHQR is used.
        // (Crossover). ====
        let mut nmin = ilaenv(12, kit.name, &opts, n, ilo, ihi, lwork);
        nmin = NTINY.max(nmin);
        // ==== NIBBLE: if the aggressive early deflation window deflates more
        // than NIBBLE percent, skip the QR sweep. ====
        let mut nibble = ilaenv(14, kit.name, &opts, n, ilo, ihi, lwork);
        nibble = 0.max(nibble);
        // ==== Accumulate reflections during ttswp? Use block 2-by-2
        // structure during matrix-matrix multiply? ====
        let mut kacc22 = ilaenv(16, kit.name, &opts, n, ilo, ihi, lwork);
        kacc22 = 0.max(kacc22);
        kacc22 = 2.min(kacc22);
        // ==== NWMAX = the largest possible deflation window for which there
        // is sufficient workspace. ====
        let nwmax = ((n - 1) / 3).min(lwork / 2);
        let mut nw = nwmax;
        // ==== NSMAX = the Largest number of simultaneous shifts for which
        // there is sufficient workspace. ====
        let mut nsmax = ((n - 3) / 6).min(2 * lwork / 3);
        nsmax -= nsmax % 2;
        // ==== NDFL: an iteration count restarted at deflation. ====
        let mut ndfl = 1;
        // ==== ITMAX = iteration limit ====
        let itmax = 30.max(2 * KEXSH) * 10.max(ihi - ilo + 1);
        // ==== Last row and column in the active block ====
        let mut kbot = ihi;
        let mut ndec = 0;
        let (mut ls, mut ld) = (0, 0);
        let mut done = false;

        // ==== Main Loop ====
        for _it in 1..=itmax {
            // ==== Done when KBOT falls off the end of the active block. ====
            if kbot < ilo {
                done = true;
                break;
            }
            // ==== Locate active block ====
            let mut k = kbot;
            while k >= ilo + 1 {
                if h.get_data()[ih(k, k - 1)] == zero {
                    break;
                }
                k -= 1;
            }
            let ktop = k;
            // ==== Select deflation window size: Typical Case: If possible
            // and advisable, nibble the entire active block. If not, use size
            // MIN(NWR,NWMAX) or MIN(NWR+1,NWMAX) depending upon which has the
            // smaller corresponding subdiagonal entry (a heuristic). ====
            let nh = kbot - ktop + 1;
            let nwupbd = nh.min(nwmax);
            if ndfl < KEXNW {
                nw = nwupbd.min(nwr);
            } else {
                nw = nwupbd.min(2 * nw);
            }
            if nw < nwmax {
                if nw >= nh - 1 {
                    nw = nh;
                } else {
                    let kwtop = kbot - nw + 1;
                    let hd = h.get_data();
                    if hd[ih(kwtop, kwtop - 1)].abs() > hd[ih(kwtop - 1, kwtop - 2)].abs() {
                        nw += 1;
                    }
                }
            }
            if ndfl < KEXNW {
                // ==== Exceptional deflation window... ====
                ndec = -1;
            } else if ndec >= 0 || nw >= nwupbd {
                ndec += 1;
                if nw - ndec < 2 {
                    ndec = 0;
                }
                nw -= ndec;
            }

            // ==== Aggressive early deflation: split workspace under the
            // subdiagonal into - an nw-by-nw work array V in the lower left-
            // hand-corner, - an NW-by-at-least-NW-but-more-is-better
            // (NHV-by-NW) horizontal work array along the bottom edge, - an
            // at-least-NW-but-more-is-better (NHV-by-NHV) vertical work
            // array along the left-hand-edge. ====
            let kv = n - nw + 1;
            let kt = nw + 1;
            let nho = (n - nw - 1) - kt + 1;
            let kwv = nw + 2;
            let nve = (n - nw) - kwv + 1;

            // ==== Aggressive early deflation ====
            {
                let hd = h.get_data();
                let (nwu, nhou, nveu) = (nw as usize, nho.max(0) as usize, nve.max(0) as usize);
                let mut vw = block(hd, ih(kv, 1), ldh_u, nwu, nwu);
                let mut tw = block(hd, ih(kv, kt), ldh_u, nwu, nhou);
                let mut wvw = block(hd, ih(kwv, 1), ldh_u, nveu, nwu);
                let (mut nls, mut nld) = (0, 0);
                (kit.aed)(
                    wantt,
                    wantz,
                    n,
                    ktop,
                    kbot,
                    nw,
                    h,
                    ldh,
                    iloz,
                    ihiz,
                    z,
                    ldz,
                    &mut nls,
                    &mut nld,
                    wr,
                    wi,
                    &mut vw,
                    nw,
                    nho,
                    &mut tw,
                    nw.max(1),
                    nve,
                    &mut wvw,
                    nve.max(1),
                    work,
                )?;
                ls = nls;
                ld = nld;
                let hd = h.get_data_mut();
                put_block(hd, ih(kv, 1), ldh_u, nwu, nwu, &vw);
                put_block(hd, ih(kv, kt), ldh_u, nwu, nhou, &tw);
                put_block(hd, ih(kwv, 1), ldh_u, nveu, nwu, &wvw);
            }

            // ==== Adjust KBOT accounting for new deflations. ====
            kbot -= ld;
            // ==== KS points to the shifts. ====
            let mut ks = kbot - ls + 1;

            // ==== Skip an expensive QR sweep if there is a (partly
            // heuristic) reason to expect that many eigenvalues will deflate
            // without it. Here, the QR sweep is skipped if many eigenvalues
            // have just been deflated or if the remaining active block is
            // small. ====
            if ld == 0 || (100 * ld <= nw * nibble && kbot - ktop + 1 > nmin.min(nwmax)) {
                // ==== NS = nominal number of simultaneous shifts. This may
                // be lowered (slightly) if DLAQR3 did not provide that many
                // shifts. ====
                let mut ns = nsmax.min(nsr).min(2.max(kbot - ktop));
                ns -= ns % 2;

                // ==== If there have been no deflations in a multiple of
                // KEXSH iterations, then try exceptional shifts. Otherwise use
                // shifts provided by DLAQR3 above or from the eigenvalues of a
                // trailing principal submatrix. ====
                if ndfl % KEXSH == 0 {
                    // ==== Exceptional shifts: same as DLAQR2. ====
                    ks = kbot - ns + 1;
                    let mut i = kbot;
                    while i >= (ks + 1).max(ktop + 2) {
                        let hd = h.get_data();
                        let ss = hd[ih(i, i - 1)].abs() + hd[ih(i - 1, i - 2)].abs();
                        let mut aa = wilk1 * ss + hd[ih(i, i)];
                        let mut bb = ss;
                        let mut cc = wilk2 * ss;
                        let mut dd = aa;
                        let (mut r1r, mut r1i, mut r2r, mut r2i, mut cs, mut sn) =
                            (zero, zero, zero, zero, zero, zero);
                        (kit.lanv2)(
                            &mut aa, &mut bb, &mut cc, &mut dd, &mut r1r, &mut r1i, &mut r2r,
                            &mut r2i, &mut cs, &mut sn,
                        );
                        wr.get_data_mut()[ix(i - 1)] = r1r;
                        wi.get_data_mut()[ix(i - 1)] = r1i;
                        wr.get_data_mut()[ix(i)] = r2r;
                        wi.get_data_mut()[ix(i)] = r2i;
                        i -= 2;
                    }
                    if ks == ktop {
                        let hv = h.get_data()[ih(ks + 1, ks + 1)];
                        wr.get_data_mut()[ix(ks + 1)] = hv;
                        wi.get_data_mut()[ix(ks + 1)] = zero;
                        wr.get_data_mut()[ix(ks)] = wr.get_data()[ix(ks + 1)];
                        wi.get_data_mut()[ix(ks)] = wi.get_data()[ix(ks + 1)];
                    }
                } else {
                    // ==== Got NS/2 or fewer shifts? Use DLAQR4 or DLAHQR on a
                    // trailing principal submatrix to get more. (Since NS <=
                    // NSMAX <=(N-3)/6, there is enough space below the
                    // subdiagonal.) ====
                    if kbot - ks + 1 <= ns / 2 {
                        ks = kbot - ns + 1;
                        let kt = n - ns + 1;
                        let nsu = ns as usize;
                        // dlacpy('A', ns, ns, H(ks,ks), ldh, H(kt,1), ldh)
                        let src = block(h.get_data(), ih(ks, ks), ldh_u, nsu, nsu);
                        put_block(h.get_data_mut(), ih(kt, 1), ldh_u, nsu, nsu, &src);
                        let mut hw = block(h.get_data(), ih(kt, 1), ldh_u, nsu, nsu);
                        let mut wrw = FortranArray::new(
                            &wr.get_data()[ix(ks)..ix(ks) + nsu].to_vec(),
                            &[nsu],
                        );
                        let mut wiw = FortranArray::new(
                            &wi.get_data()[ix(ks)..ix(ks) + nsu].to_vec(),
                            &[nsu],
                        );
                        let mut zdum = FortranArray::new(&[zero], &[1, 1]);
                        let inf = match kit.qr4 {
                            Some(qr4) if ns > nmin => qr4(
                                false, false, ns, 1, ns, &mut hw, ns, &mut wrw, &mut wiw, 1, 1,
                                &mut zdum, 1, work,
                            )?,
                            _ => (kit.lahqr)(
                                false, false, ns, 1, ns, &mut hw, ns, &mut wrw, &mut wiw, 1, 1,
                                &mut zdum, 1,
                            )?,
                        };
                        put_block(h.get_data_mut(), ih(kt, 1), ldh_u, nsu, nsu, &hw);
                        wr.get_data_mut()[ix(ks)..ix(ks) + nsu].copy_from_slice(wrw.get_data());
                        wi.get_data_mut()[ix(ks)..ix(ks) + nsu].copy_from_slice(wiw.get_data());
                        ks += inf;

                        // ==== In case of a rare QR failure use eigenvalues of
                        // the trailing 2-by-2 principal submatrix. ====
                        if ks >= kbot {
                            let hd = h.get_data();
                            let mut aa = hd[ih(kbot - 1, kbot - 1)];
                            let mut cc = hd[ih(kbot, kbot - 1)];
                            let mut bb = hd[ih(kbot - 1, kbot)];
                            let mut dd = hd[ih(kbot, kbot)];
                            let (mut r1r, mut r1i, mut r2r, mut r2i, mut cs, mut sn) =
                                (zero, zero, zero, zero, zero, zero);
                            (kit.lanv2)(
                                &mut aa, &mut bb, &mut cc, &mut dd, &mut r1r, &mut r1i, &mut r2r,
                                &mut r2i, &mut cs, &mut sn,
                            );
                            wr.get_data_mut()[ix(kbot - 1)] = r1r;
                            wi.get_data_mut()[ix(kbot - 1)] = r1i;
                            wr.get_data_mut()[ix(kbot)] = r2r;
                            wi.get_data_mut()[ix(kbot)] = r2i;
                            ks = kbot - 1;
                        }
                    }

                    if kbot - ks + 1 > ns {
                        // ==== Sort the shifts (Helps a little) Bubble sort
                        // keeps complex conjugate pairs together. ====
                        let mut sorted = false;
                        let mut k = kbot;
                        while k >= ks + 1 {
                            if sorted {
                                break;
                            }
                            sorted = true;
                            for i in ks..k {
                                let (wrd, wid) = (wr.get_data_mut(), wi.get_data_mut());
                                if wrd[ix(i)].abs() + wid[ix(i)].abs()
                                    < wrd[ix(i + 1)].abs() + wid[ix(i + 1)].abs()
                                {
                                    sorted = false;
                                    wrd.swap(ix(i), ix(i + 1));
                                    wid.swap(ix(i), ix(i + 1));
                                }
                            }
                            k -= 1;
                        }
                    }

                    // ==== Shuffle shifts into pairs of real shifts and pairs
                    // of complex conjugate shifts assuming complex conjugate
                    // shifts are already adjacent to one another. (Yes,
                    // they are.) ====
                    let mut i = kbot;
                    while i >= ks + 2 {
                        let (wrd, wid) = (wr.get_data_mut(), wi.get_data_mut());
                        if wid[ix(i)] != -wid[ix(i - 1)] {
                            let swap = wrd[ix(i)];
                            wrd[ix(i)] = wrd[ix(i - 1)];
                            wrd[ix(i - 1)] = wrd[ix(i - 2)];
                            wrd[ix(i - 2)] = swap;
                            let swap = wid[ix(i)];
                            wid[ix(i)] = wid[ix(i - 1)];
                            wid[ix(i - 1)] = wid[ix(i - 2)];
                            wid[ix(i - 2)] = swap;
                        }
                        i -= 2;
                    }
                }

                // ==== If there are only two shifts and both are real, then use
                // only one. ====
                if kbot - ks + 1 == 2 && wi.get_data()[ix(kbot)] == zero {
                    let hkk = h.get_data()[ih(kbot, kbot)];
                    let (wrd, _) = (wr.get_data_mut(), ());
                    if (wrd[ix(kbot)] - hkk).abs() < (wrd[ix(kbot - 1)] - hkk).abs() {
                        wrd[ix(kbot - 1)] = wrd[ix(kbot)];
                    } else {
                        wrd[ix(kbot)] = wrd[ix(kbot - 1)];
                    }
                }

                // ==== Use up to NS of the smallest magnitude shifts. If there
                // aren't NS shifts available, then use them all, possibly
                // dropping one to make the number of shifts even. ====
                ns = ns.min(kbot - ks + 1);
                ns -= ns % 2;
                ks = kbot - ns + 1;

                // ==== Small-bulge multi-shift QR sweep: split workspace under
                // the subdiagonal into - a KDU-by-KDU work array U in the
                // lower left-hand-corner, - a KDU-by-at-least-KDU-but-more-is-
                // better (KDU-by-NHo) horizontal work array WH along the bottom
                // edge, - and an at-least-KDU-but-more-is-better-by-KDU (NVE-
                // by-KDU) vertical work WV arrow along the left-hand-edge. ====
                let kdu = 2 * ns;
                let ku = n - kdu + 1;
                let kwh = kdu + 1;
                let nho = (n - kdu + 1 - 4) - (kdu + 1) + 1;
                let kwv = kdu + 4;
                let nve = n - kdu - kwv + 1;

                // ==== Small-bulge multi-shift QR sweep ====
                let (kduu, nhou, nveu) = (kdu as usize, nho.max(0) as usize, nve.max(0) as usize);
                let mut uw = block(h.get_data(), ih(ku, 1), ldh_u, kduu, kduu);
                let mut wvw = block(h.get_data(), ih(kwv, 1), ldh_u, nveu, kduu);
                let mut whw = block(h.get_data(), ih(ku, kwh), ldh_u, kduu, nhou);
                let nsu = ns as usize;
                let mut srw = FortranArray::new(
                    &wr.get_data()[ix(ks)..ix(ks) + nsu.max(1)].to_vec(),
                    &[nsu.max(1)],
                );
                let mut siw = FortranArray::new(
                    &wi.get_data()[ix(ks)..ix(ks) + nsu.max(1)].to_vec(),
                    &[nsu.max(1)],
                );
                (kit.laqr5)(
                    wantt,
                    wantz,
                    kacc22,
                    n,
                    ktop,
                    kbot,
                    ns,
                    &mut srw,
                    &mut siw,
                    h,
                    ldh,
                    iloz,
                    ihiz,
                    z,
                    ldz,
                    work,
                    3,
                    &mut uw,
                    kdu.max(1),
                    nve,
                    &mut wvw,
                    nve.max(1),
                    nho,
                    &mut whw,
                    kdu.max(1),
                )?;
                let hd = h.get_data_mut();
                put_block(hd, ih(ku, 1), ldh_u, kduu, kduu, &uw);
                put_block(hd, ih(kwv, 1), ldh_u, nveu, kduu, &wvw);
                put_block(hd, ih(ku, kwh), ldh_u, kduu, nhou, &whw);
                wr.get_data_mut()[ix(ks)..ix(ks) + nsu].copy_from_slice(&srw.get_data()[..nsu]);
                wi.get_data_mut()[ix(ks)..ix(ks) + nsu].copy_from_slice(&siw.get_data()[..nsu]);
            }

            // ==== Note progress (or the lack of it). ====
            if ld > 0 {
                ndfl = 1;
            } else {
                ndfl += 1;
            }
            // ==== End of main loop ====
        }
        if !done {
            // ==== Iteration limit exceeded. Set INFO to show where the
            // problem occurred and exit. ====
            info = kbot;
        }
        let _ = (ls, ld);
    }

    // ==== Return the optimal value of LWORK. ====
    work.get_data_mut()[0] = as_r(lwkopt);
    Ok(info)
}

// ---------------------------------------------------------------- complex ---

type CAed<T> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    &mut i32,
    &mut i32,
    &mut Fa<T>,
    &mut Fa<T>,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<T>,
) -> Result<()>;
type CLahqr<T> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<T>,
    i32,
    i32,
    &mut Fa<T>,
    i32,
) -> Result<i32>;
type CQr4<T> = crate::laqr2::CLahqr13<T>;
type CLaqr5<T> = fn(
    bool,
    bool,
    i32,
    i32,
    i32,
    i32,
    i32,
    &Fa<T>,
    &mut Fa<T>,
    i32,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<T>,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    i32,
    &mut Fa<T>,
    i32,
) -> Result<()>;

#[derive(Clone, Copy)]
struct CKit<T: Number> {
    name: &'static str,
    aed: CAed<T>,
    aed_ws: fn(i32, i32, i32) -> i32,
    lahqr: CLahqr<T>,
    qr4: Option<CQr4<T>>,
    laqr5: CLaqr5<T>,
    sqrt: fn(T) -> T,
}

fn csqrt32(z: Complex<f32>) -> Complex<f32> {
    csqrt(z)
}
fn csqrt64(z: Complex<f64>) -> Complex<f64> {
    csqrt(z)
}

macro_rules! claqr0_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $nm:literal, $aed:ident, $aed_ws:ident,
     $lahqr:ident, $qr4:expr, $laqr5:ident, $sqrt:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            h: &mut FortranArray<$t>,
            ldh: i32,
            w: &mut FortranArray<$t>,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let kit = CKit {
                name: $nm,
                aed: $aed,
                aed_ws: $aed_ws,
                lahqr: $lahqr,
                qr4: $qr4,
                laqr5: $laqr5,
                sqrt: $sqrt,
            };
            laqr0_complex(wantt, wantz, n, ilo, ihi, h, ldh, w, iloz, ihiz, z, ldz, work, &kit)
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(n: i32, ilo: i32, ihi: i32, wantt: bool, wantz: bool) -> i32 {
            let kit = CKit::<$t> {
                name: $nm,
                aed: $aed,
                aed_ws: $aed_ws,
                lahqr: $lahqr,
                qr4: $qr4,
                laqr5: $laqr5,
                sqrt: $sqrt,
            };
            cquery(&kit, wantt, wantz, n, ilo, ihi).0
        }
    };
}

claqr0_api!(
    /// Complex Single Precision implementation of `laqr0`
    claqr0,
    claqr0_work_size,
    Complex<f32>,
    "CLAQR0",
    claqr3,
    claqr3_work_size,
    clahqr,
    Some(claqr4),
    claqr5,
    csqrt32
);
claqr0_api!(
    /// Complex Double Precision implementation of `laqr0`
    zlaqr0,
    zlaqr0_work_size,
    Complex<f64>,
    "ZLAQR0",
    zlaqr3,
    zlaqr3_work_size,
    zlahqr,
    Some(zlaqr4),
    zlaqr5,
    csqrt64
);
claqr0_api!(
    /// Complex Single Precision implementation of `laqr4`
    claqr4,
    claqr4_work_size,
    Complex<f32>,
    "CLAQR4",
    claqr2,
    claqr2_work_size,
    clahqr,
    None,
    claqr5,
    csqrt32
);
claqr0_api!(
    /// Complex Double Precision implementation of `laqr4`
    zlaqr4,
    zlaqr4_work_size,
    Complex<f64>,
    "ZLAQR4",
    zlaqr2,
    zlaqr2_work_size,
    zlahqr,
    None,
    zlaqr5,
    csqrt64
);

fn cquery<T: Number>(
    kit: &CKit<T>,
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
) -> (i32, i32, i32) {
    if n == 0 || n <= NTINY {
        return (1, 0, 0);
    }
    let opts = jbcmpz(wantt, wantz);
    let mut nwr = ilaenv(13, kit.name, &opts, n, ilo, ihi, 0);
    nwr = 2.max(nwr);
    nwr = (ihi - ilo + 1).min((n - 1) / 3).min(nwr);
    let mut nsr = ilaenv(15, kit.name, &opts, n, ilo, ihi, 0);
    nsr = nsr.min((n - 3) / 6).min(ihi - ilo);
    nsr = 2.max(nsr - nsr % 2);
    let lws = (kit.aed_ws)(ilo, ihi, nwr + 1);
    ((3 * nsr / 2).max(lws), nwr, nsr)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn laqr0_complex<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut Fa<T>,
    ldh: i32,
    w: &mut Fa<T>,
    iloz: i32,
    ihiz: i32,
    z: &mut Fa<T>,
    ldz: i32,
    work: &mut Fa<T>,
    kit: &CKit<T>,
) -> Result<i32> {
    let (zero, one) = (T::zero(), T::one());
    let cr = T::from_real;
    let cabs1 = |x: T| x.abs1();
    let wilk1 = R::from(0.75_f64).expect("0.75");
    let two = R::from(2.0_f64).expect("2");
    let lwork = work.get_data().len() as i32;
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    let ldh_u = ldh as usize;
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let ix = |i: i32| (i - 1) as usize;
    let mut info = 0;

    // ==== Quick return for N = 0: nothing to do. ====
    if n == 0 {
        work.get_data_mut()[0] = one;
        return Ok(0);
    }

    let lwkopt;
    if n <= NTINY {
        // ==== Tiny matrices must use ZLAHQR. ====
        lwkopt = 1;
        info = (kit.lahqr)(wantt, wantz, n, ilo, ihi, h, ldh, w, iloz, ihiz, z, ldz)?;
    } else {
        let opts = jbcmpz(wantt, wantz);
        let (lw, nwr, nsr) = cquery(kit, wantt, wantz, n, ilo, ihi);
        lwkopt = lw;
        let mut nmin = ilaenv(12, kit.name, &opts, n, ilo, ihi, lwork);
        nmin = NTINY.max(nmin);
        let mut nibble = ilaenv(14, kit.name, &opts, n, ilo, ihi, lwork);
        nibble = 0.max(nibble);
        let mut kacc22 = ilaenv(16, kit.name, &opts, n, ilo, ihi, lwork);
        kacc22 = 0.max(kacc22);
        kacc22 = 2.min(kacc22);
        let nwmax = ((n - 1) / 3).min(lwork / 2);
        let mut nw = nwmax;
        let mut nsmax = ((n - 3) / 6).min(2 * lwork / 3);
        nsmax -= nsmax % 2;
        let mut ndfl = 1;
        let itmax = 30.max(2 * KEXSH) * 10.max(ihi - ilo + 1);
        let mut kbot = ihi;
        let mut ndec = 0;
        let mut done = false;

        // ==== Main Loop ====
        for _it in 1..=itmax {
            if kbot < ilo {
                done = true;
                break;
            }
            // ==== Locate active block ====
            let mut k = kbot;
            while k >= ilo + 1 {
                if h.get_data()[ih(k, k - 1)] == zero {
                    break;
                }
                k -= 1;
            }
            let ktop = k;
            let nh = kbot - ktop + 1;
            let nwupbd = nh.min(nwmax);
            if ndfl < KEXNW {
                nw = nwupbd.min(nwr);
            } else {
                nw = nwupbd.min(2 * nw);
            }
            if nw < nwmax {
                if nw >= nh - 1 {
                    nw = nh;
                } else {
                    let kwtop = kbot - nw + 1;
                    let hd = h.get_data();
                    if cabs1(hd[ih(kwtop, kwtop - 1)]) > cabs1(hd[ih(kwtop - 1, kwtop - 2)]) {
                        nw += 1;
                    }
                }
            }
            if ndfl < KEXNW {
                ndec = -1;
            } else if ndec >= 0 || nw >= nwupbd {
                ndec += 1;
                if nw - ndec < 2 {
                    ndec = 0;
                }
                nw -= ndec;
            }

            let kv = n - nw + 1;
            let kt = nw + 1;
            let nho = (n - nw - 1) - kt + 1;
            let kwv = nw + 2;
            let nve = (n - nw) - kwv + 1;

            // ==== Aggressive early deflation ====
            let (ls, ld);
            {
                let hd = h.get_data();
                let (nwu, nhou, nveu) = (nw as usize, nho.max(0) as usize, nve.max(0) as usize);
                let mut vw = block(hd, ih(kv, 1), ldh_u, nwu, nwu);
                let mut tw = block(hd, ih(kv, kt), ldh_u, nwu, nhou);
                let mut wvw = block(hd, ih(kwv, 1), ldh_u, nveu, nwu);
                let (mut nls, mut nld) = (0, 0);
                (kit.aed)(
                    wantt,
                    wantz,
                    n,
                    ktop,
                    kbot,
                    nw,
                    h,
                    ldh,
                    iloz,
                    ihiz,
                    z,
                    ldz,
                    &mut nls,
                    &mut nld,
                    w,
                    &mut vw,
                    nw,
                    nho,
                    &mut tw,
                    nw.max(1),
                    nve,
                    &mut wvw,
                    nve.max(1),
                    work,
                )?;
                ls = nls;
                ld = nld;
                let hd = h.get_data_mut();
                put_block(hd, ih(kv, 1), ldh_u, nwu, nwu, &vw);
                put_block(hd, ih(kv, kt), ldh_u, nwu, nhou, &tw);
                put_block(hd, ih(kwv, 1), ldh_u, nveu, nwu, &wvw);
            }

            // ==== Adjust KBOT accounting for new deflations. ====
            kbot -= ld;
            // ==== KS points to the shifts. ====
            let mut ks = kbot - ls + 1;

            if ld == 0 || (100 * ld <= nw * nibble && kbot - ktop + 1 > nmin.min(nwmax)) {
                let mut ns = nsmax.min(nsr).min(2.max(kbot - ktop));
                ns -= ns % 2;

                if ndfl % KEXSH == 0 {
                    // ==== Exceptional shifts: same as ZLAQR2. ====
                    ks = kbot - ns + 1;
                    let mut i = kbot;
                    while i >= ks + 1 {
                        let hd = h.get_data();
                        let wi = hd[ih(i, i)] + cr(wilk1 * cabs1(hd[ih(i, i - 1)]));
                        w.get_data_mut()[ix(i)] = wi;
                        w.get_data_mut()[ix(i - 1)] = wi;
                        i -= 2;
                    }
                } else {
                    // ==== Got NS/2 or fewer shifts? Use ZLAQR4 or ZLAHQR on a
                    // trailing principal submatrix to get more. ====
                    if kbot - ks + 1 <= ns / 2 {
                        ks = kbot - ns + 1;
                        let kt = n - ns + 1;
                        let nsu = ns as usize;
                        let src = block(h.get_data(), ih(ks, ks), ldh_u, nsu, nsu);
                        put_block(h.get_data_mut(), ih(kt, 1), ldh_u, nsu, nsu, &src);
                        let mut hw = block(h.get_data(), ih(kt, 1), ldh_u, nsu, nsu);
                        let mut ww =
                            FortranArray::new(&w.get_data()[ix(ks)..ix(ks) + nsu].to_vec(), &[nsu]);
                        let mut zdum = FortranArray::new(&[zero], &[1, 1]);
                        let inf = match kit.qr4 {
                            Some(qr4) if ns > nmin => qr4(
                                false, false, ns, 1, ns, &mut hw, ns, &mut ww, 1, 1, &mut zdum, 1,
                                work,
                            )?,
                            _ => (kit.lahqr)(
                                false, false, ns, 1, ns, &mut hw, ns, &mut ww, 1, 1, &mut zdum, 1,
                            )?,
                        };
                        put_block(h.get_data_mut(), ih(kt, 1), ldh_u, nsu, nsu, &hw);
                        w.get_data_mut()[ix(ks)..ix(ks) + nsu].copy_from_slice(ww.get_data());
                        ks += inf;

                        // ==== In case of a rare QR failure use eigenvalues of
                        // the trailing 2-by-2 principal submatrix. ====
                        if ks >= kbot {
                            let hd = h.get_data();
                            let s = cabs1(hd[ih(kbot - 1, kbot - 1)])
                                + cabs1(hd[ih(kbot, kbot - 1)])
                                + cabs1(hd[ih(kbot - 1, kbot)])
                                + cabs1(hd[ih(kbot, kbot)]);
                            let sc = cr(s);
                            let aa = hd[ih(kbot - 1, kbot - 1)].fortran_div(sc);
                            let cc = hd[ih(kbot, kbot - 1)].fortran_div(sc);
                            let bb = hd[ih(kbot - 1, kbot)].fortran_div(sc);
                            let dd = hd[ih(kbot, kbot)].fortran_div(sc);
                            let tr2 = (aa + dd).fortran_div(cr(two));
                            let det = (aa - tr2) * (dd - tr2) - bb * cc;
                            let rtdisc = (kit.sqrt)(-det);
                            w.get_data_mut()[ix(kbot - 1)] = (tr2 + rtdisc) * sc;
                            w.get_data_mut()[ix(kbot)] = (tr2 - rtdisc) * sc;
                            ks = kbot - 1;
                        }
                    }

                    if kbot - ks + 1 > ns {
                        // ==== Sort the shifts (Helps a little) ====
                        let mut sorted = false;
                        let mut k = kbot;
                        while k >= ks + 1 {
                            if sorted {
                                break;
                            }
                            sorted = true;
                            for i in ks..k {
                                let wd = w.get_data_mut();
                                if cabs1(wd[ix(i)]) < cabs1(wd[ix(i + 1)]) {
                                    sorted = false;
                                    wd.swap(ix(i), ix(i + 1));
                                }
                            }
                            k -= 1;
                        }
                    }
                }

                // ==== If there are only two shifts, then use only one. ====
                if kbot - ks + 1 == 2 {
                    let hkk = h.get_data()[ih(kbot, kbot)];
                    let wd = w.get_data_mut();
                    if cabs1(wd[ix(kbot)] - hkk) < cabs1(wd[ix(kbot - 1)] - hkk) {
                        wd[ix(kbot - 1)] = wd[ix(kbot)];
                    } else {
                        wd[ix(kbot)] = wd[ix(kbot - 1)];
                    }
                }

                // ==== Use up to NS of the smallest magnitude shifts. ====
                ns = ns.min(kbot - ks + 1);
                ns -= ns % 2;
                ks = kbot - ns + 1;

                // ==== Small-bulge multi-shift QR sweep ====
                let kdu = 2 * ns;
                let ku = n - kdu + 1;
                let kwh = kdu + 1;
                let nho = (n - kdu + 1 - 4) - (kdu + 1) + 1;
                let kwv = kdu + 4;
                let nve = n - kdu - kwv + 1;
                let (kduu, nhou, nveu) = (kdu as usize, nho.max(0) as usize, nve.max(0) as usize);
                let mut uw = block(h.get_data(), ih(ku, 1), ldh_u, kduu, kduu);
                let mut wvw = block(h.get_data(), ih(kwv, 1), ldh_u, nveu, kduu);
                let mut whw = block(h.get_data(), ih(ku, kwh), ldh_u, kduu, nhou);
                let nsu = ns as usize;
                let sw = FortranArray::new(
                    &w.get_data()[ix(ks)..ix(ks) + nsu.max(1)].to_vec(),
                    &[nsu.max(1)],
                );
                (kit.laqr5)(
                    wantt,
                    wantz,
                    kacc22,
                    n,
                    ktop,
                    kbot,
                    ns,
                    &sw,
                    h,
                    ldh,
                    iloz,
                    ihiz,
                    z,
                    ldz,
                    work,
                    3,
                    &mut uw,
                    kdu.max(1),
                    nve,
                    &mut wvw,
                    nve.max(1),
                    nho,
                    &mut whw,
                    kdu.max(1),
                )?;
                let hd = h.get_data_mut();
                put_block(hd, ih(ku, 1), ldh_u, kduu, kduu, &uw);
                put_block(hd, ih(kwv, 1), ldh_u, nveu, kduu, &wvw);
                put_block(hd, ih(ku, kwh), ldh_u, kduu, nhou, &whw);
            }

            // ==== Note progress (or the lack of it). ====
            if ld > 0 {
                ndfl = 1;
            } else {
                ndfl += 1;
            }
        }
        if !done {
            // ==== Iteration limit exceeded. Set INFO to show where the
            // problem occurred and exit. ====
            info = kbot;
        }
    }

    // ==== Return the optimal value of LWORK. ====
    work.get_data_mut()[0] = as_t(lwkopt);
    Ok(info)
}
