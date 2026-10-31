//! Performs aggressive early deflation on the active block of an upper
//! Hessenberg matrix (`laqr2`, which uses [`crate::lahqr`] on the deflation
//! window, and `laqr3`, which uses [`crate::laqr4`] for large windows).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqr2`/`laqr3` accept as input an upper Hessenberg matrix `H` and
//! performs an orthogonal similarity transformation designed to detect and
//! deflate fully converged eigenvalues from a trailing principal submatrix
//! (the "aggressive early deflation" window of size `nw`). On output `H` has
//! been overwritten by a new Hessenberg matrix that is a perturbation of an
//! orthogonal similarity transformation of the input.
//!
//! # Arguments
//! - `wantt`, `wantz`: Whether the Schur form `T` / the Schur vectors `Z` are
//!   being computed.
//! - `n`: The order of `H`.
//! - `ktop`, `kbot`: The active block `H(ktop:kbot, ktop:kbot)`.
//! - `nw`: The size of the deflation window (`2 <= nw <= kbot-ktop+1`).
//! - `h`, `ldh`: `[in,out]` the Hessenberg matrix.
//! - `iloz`, `ihiz`, `z`, `ldz`: The rows of `Z` to update, and `Z`.
//! - `ns`: `[out]` the number of unconverged (shift) eigenvalues returned.
//! - `nd`: `[out]` the number of converged (deflated) eigenvalues.
//! - `sr`, `si`: `[out]` the real and imaginary parts of the unconverged
//!   eigenvalues in `kbot-nd-ns+1:kbot-nd`, and of the converged ones after.
//! - `v`, `ldv`: Scratch, `nw` by `nw`.
//! - `nh`, `t`, `ldt`: Scratch of `nw` by `nh` columns.
//! - `nv`, `wv`, `ldwv`: Scratch of `nv` by `nw`.
//! - `work`: Workspace; its length plays the reference's `LWORK` (the
//!   `*_work_size` functions give the optimum).
//!
//! # Note
//! The reference's `LWORK = -1` workspace query is available as
//! [`dlaqr2_work_size`] and friends. There are no argument checks in the
//! reference.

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
use crate::gehrd::{
    cgehrd, cgehrd_work_size, dgehrd, dgehrd_work_size, sgehrd, sgehrd_work_size, zgehrd,
    zgehrd_work_size,
};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::lahqr::{clahqr, dlahqr, slahqr, zlahqr};
use crate::lahr2::Gemm;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanv2::{dlanv2, slanv2};
use crate::laqr0::{
    claqr4, claqr4_work_size, dlaqr4, dlaqr4_work_size, slaqr4, slaqr4_work_size, zlaqr4,
    zlaqr4_work_size,
};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Compz, Side, Trans};
use crate::ormhr::{
    cunmhr, cunmhr_work_size, dormhr, dormhr_work_size, sormhr, sormhr_work_size, zunmhr,
    zunmhr_work_size,
};
use crate::trexc::{ctrexc, dtrexc, strexc, ztrexc};
use num_core::complex::Complex;

type Fa<R> = FortranArray<R>;
type Gehrd<R> = fn(i32, i32, i32, &mut Fa<R>, i32, &mut Fa<R>, &mut Fa<R>) -> Result<()>;
type Ormhr<R> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    i32,
    &Fa<R>,
    i32,
    &Fa<R>,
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
type Laqr4<R> = Lahqr13<R>;
/// `laqr4`/`laqr0`: the `lahqr` interface plus a workspace.
pub(crate) type Lahqr13<R> = fn(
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
    &mut Fa<R>,
) -> Result<i32>;
type Trexc<R> =
    fn(Compz, i32, &mut Fa<R>, i32, &mut Fa<R>, i32, &mut i32, &mut i32, &mut Fa<R>) -> Result<i32>;
type Lanv2<R> = fn(&mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R);
type Larf1f<R> = fn(Side, i32, i32, &Fa<R>, i32, R, &mut Fa<R>, i32, &mut Fa<R>) -> Result<()>;
type Larfg<R> = fn(i32, &mut R, &mut Fa<R>, i32, &mut R);

#[derive(Clone, Copy)]
pub(crate) struct Kit<R: RealScalar> {
    pub safmin: R,
    pub ulp: R,
    pub gehrd: Gehrd<R>,
    pub gehrd_ws: fn(i32, i32, i32) -> i32,
    pub ormhr: Ormhr<R>,
    pub ormhr_ws: fn(Side, Trans, i32, i32, i32, i32) -> i32,
    pub lahqr: Lahqr<R>,
    /// `Some` for `laqr3`: the recursive-style solver for large windows and
    /// its workspace query.
    pub laqr4: Option<(Laqr4<R>, fn(i32, i32, i32, bool, bool) -> i32)>,
    pub trexc: Trexc<R>,
    pub lanv2: Lanv2<R>,
    pub larf1f: Larf1f<R>,
    pub larfg: Larfg<R>,
    pub gemm: Gemm<R>,
}

macro_rules! laqr2_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $r:ty, $lam:ident, $gehrd:ident, $gehrd_ws:ident,
     $ormhr:ident, $ormhr_ws:ident, $lahqr:ident, $laqr4:expr, $trexc:ident, $lanv2:ident,
     $larf1f:ident, $larfg:ident, $gemm:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            n: i32,
            ktop: i32,
            kbot: i32,
            nw: i32,
            h: &mut FortranArray<$r>,
            ldh: i32,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$r>,
            ldz: i32,
            ns: &mut i32,
            nd: &mut i32,
            sr: &mut FortranArray<$r>,
            si: &mut FortranArray<$r>,
            v: &mut FortranArray<$r>,
            ldv: i32,
            nh: i32,
            t: &mut FortranArray<$r>,
            ldt: i32,
            nv: i32,
            wv: &mut FortranArray<$r>,
            ldwv: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<()> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                gehrd: $gehrd,
                gehrd_ws: $gehrd_ws,
                ormhr: $ormhr,
                ormhr_ws: $ormhr_ws,
                lahqr: $lahqr,
                laqr4: $laqr4,
                trexc: $trexc,
                lanv2: $lanv2,
                larf1f: $larf1f,
                larfg: $larfg,
                gemm: $gemm,
            };
            laqr2(
                wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, ns, nd, sr, si, v,
                ldv, nh, t, ldt, nv, wv, ldwv, work, &kit,
            )
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(ktop: i32, kbot: i32, nw: i32) -> i32 {
            let kit = Kit::<$r> {
                safmin: 0.0,
                ulp: 0.0,
                gehrd: $gehrd,
                gehrd_ws: $gehrd_ws,
                ormhr: $ormhr,
                ormhr_ws: $ormhr_ws,
                lahqr: $lahqr,
                laqr4: $laqr4,
                trexc: $trexc,
                lanv2: $lanv2,
                larf1f: $larf1f,
                larfg: $larfg,
                gemm: $gemm,
            };
            lwkopt(&kit, ktop, kbot, nw)
        }
    };
}

laqr2_wrapper!(
    /// Real Single Precision implementation of `laqr2`
    slaqr2,
    slaqr2_work_size,
    f32,
    slamch,
    sgehrd,
    sgehrd_work_size,
    sormhr,
    sormhr_work_size,
    slahqr,
    None,
    strexc,
    slanv2,
    slarf1f,
    slarfg,
    sgemm
);
laqr2_wrapper!(
    /// Real Double Precision implementation of `laqr2`
    dlaqr2,
    dlaqr2_work_size,
    f64,
    dlamch,
    dgehrd,
    dgehrd_work_size,
    dormhr,
    dormhr_work_size,
    dlahqr,
    None,
    dtrexc,
    dlanv2,
    dlarf1f,
    dlarfg,
    dgemm
);
laqr2_wrapper!(
    /// Real Single Precision implementation of `laqr3`
    slaqr3,
    slaqr3_work_size,
    f32,
    slamch,
    sgehrd,
    sgehrd_work_size,
    sormhr,
    sormhr_work_size,
    slahqr,
    Some((slaqr4, slaqr4_work_size)),
    strexc,
    slanv2,
    slarf1f,
    slarfg,
    sgemm
);
laqr2_wrapper!(
    /// Real Double Precision implementation of `laqr3`
    dlaqr3,
    dlaqr3_work_size,
    f64,
    dlamch,
    dgehrd,
    dgehrd_work_size,
    dormhr,
    dormhr_work_size,
    dlahqr,
    Some((dlaqr4, dlaqr4_work_size)),
    dtrexc,
    dlanv2,
    dlarf1f,
    dlarfg,
    dgemm
);

fn lwkopt<R: RealScalar>(kit: &Kit<R>, ktop: i32, kbot: i32, nw: i32) -> i32 {
    let jw = nw.min(kbot - ktop + 1);
    if jw <= 2 {
        1
    } else {
        let lwk1 = (kit.gehrd_ws)(jw, 1, jw - 1);
        let lwk2 = (kit.ormhr_ws)(Side::Right, Trans::NoTranspose, jw, jw, 1, jw - 1);
        match kit.laqr4 {
            Some((_, ws)) => {
                let lwk3 = ws(jw, 1, jw, true, true);
                (jw + lwk1.max(lwk2)).max(lwk3)
            }
            None => jw + lwk1.max(lwk2),
        }
    }
}

/// `C(0..rows, 0..cols) := op(A) * op(B)` computed from windows of flat
/// arrays, written into `out` at `ooff` with leading dimension `ldo`.
#[allow(clippy::too_many_arguments)]
fn gemm_into<R: RealScalar>(
    kit: &Kit<R>,
    (ta, tb): (Trans, Trans),
    (m, n, k): (i32, i32, i32),
    (a, aoff, lda): (&[R], usize, usize),
    (b, boff, ldb): (&[R], usize, usize),
    (out, ooff, ldo): (&mut [R], usize, usize),
) -> Result<()> {
    let (zero, one) = (R::zero(), R::one());
    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let (arows, acols) = if ta == Trans::NoTranspose {
        (mu, ku)
    } else {
        (ku, mu)
    };
    let (brows, bcols) = if tb == Trans::NoTranspose {
        (ku, nu)
    } else {
        (nu, ku)
    };
    let am = block(a, aoff, lda, arows, acols);
    let bm = block(b, boff, ldb, brows, bcols);
    let mut cm = FortranArray::new(&vec![zero; mu.max(1) * nu.max(1)], &[mu.max(1), nu.max(1)]);
    (kit.gemm)(
        ta,
        tb,
        m,
        n,
        k,
        one,
        &am,
        arows.max(1) as i32,
        &bm,
        brows.max(1) as i32,
        zero,
        &mut cm,
        mu.max(1) as i32,
    )?;
    for c in 0..nu {
        for r in 0..mu {
            out[ooff + r + c * ldo] = cm.get_data()[r + c * mu.max(1)];
        }
    }
    Ok(())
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
fn laqr2<R: RealScalar>(
    wantt: bool,
    wantz: bool,
    n: i32,
    ktop: i32,
    kbot: i32,
    nw: i32,
    h: &mut Fa<R>,
    ldh: i32,
    iloz: i32,
    ihiz: i32,
    z: &mut Fa<R>,
    ldz: i32,
    ns: &mut i32,
    nd: &mut i32,
    sr: &mut Fa<R>,
    si: &mut Fa<R>,
    v: &mut Fa<R>,
    ldv: i32,
    nh: i32,
    t: &mut Fa<R>,
    ldt: i32,
    nv: i32,
    wv: &mut Fa<R>,
    ldwv: i32,
    work: &mut Fa<R>,
    kit: &Kit<R>,
) -> Result<()> {
    let (zero, one) = (R::zero(), R::one());
    let as_r = |x: i32| R::from(f64::from(x)).expect("an i32 fits every Float");
    let lwork = work.get_data().len() as i32;

    // ==== Estimate optimal workspace. ====
    let lwkopt = lwkopt(kit, ktop, kbot, nw);

    // ==== Nothing to do for an empty active block ... ====
    *ns = 0;
    *nd = 0;
    work.get_data_mut()[0] = one;
    if ktop > kbot {
        return Ok(());
    }
    // ... nor for an empty deflation window.
    if nw < 1 {
        return Ok(());
    }

    // ==== Machine constants ====
    let safmin = kit.safmin;
    let ulp = kit.ulp;
    let smlnum = safmin * (as_r(n) / ulp);

    // ==== Setup deflation window ====
    let jw = nw.min(kbot - ktop + 1);
    let kwtop = kbot - jw + 1;
    let (ldh_u, ldz_u, ldv_u, ldt_u, ldwv_u) = (
        ldh as usize,
        ldz as usize,
        ldv as usize,
        ldt as usize,
        ldwv as usize,
    );
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let iz = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldz_u;
    let iv = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldv_u;
    let it = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldt_u;
    let hd = h.get_data_mut();
    let zd = z.get_data_mut();
    let ix = |i: i32| (i - 1) as usize;

    let mut s = if kwtop == ktop {
        zero
    } else {
        hd[ih(kwtop, kwtop - 1)]
    };

    if kbot == kwtop {
        // ==== 1-by-1 deflation window: not much to do ====
        sr.get_data_mut()[ix(kwtop)] = hd[ih(kwtop, kwtop)];
        si.get_data_mut()[ix(kwtop)] = zero;
        *ns = 1;
        *nd = 0;
        if s.abs() <= smlnum.gmax(ulp * hd[ih(kwtop, kwtop)].abs()) {
            *ns = 0;
            *nd = 1;
            if kwtop > ktop {
                hd[ih(kwtop, kwtop - 1)] = zero;
            }
        }
        work.get_data_mut()[0] = one;
        return Ok(());
    }

    // ==== Convert to spike-triangular form. (In case of a rare QR failure,
    // this routine continues to do aggressive early deflation using that
    // part of the deflation window that converged using INFQR here and
    // there to keep track.) ====
    {
        let td = t.get_data_mut();
        // dlacpy('U', jw, jw, H(kwtop,kwtop), ldh, T, ldt)
        for c in 1..=jw {
            for r in 1..=c {
                td[it(r, c)] = hd[ih(kwtop + r - 1, kwtop + c - 1)];
            }
        }
        // dcopy(jw-1, H(kwtop+1,kwtop), ldh+1, T(2,1), ldt+1)
        for q in 0..(jw - 1) {
            td[it(2 + q, 1 + q)] = hd[ih(kwtop + 1 + q, kwtop + q)];
        }
        let vd = v.get_data_mut();
        for c in 1..=jw {
            for r in 1..=jw {
                vd[iv(r, c)] = if r == c { one } else { zero };
            }
        }
    }
    // Eigenvalues of the window into SR/SI(kwtop..), via a copy.
    let mut wr_w = FortranArray::new(
        &sr.get_data()[ix(kwtop)..ix(kwtop) + jw as usize].to_vec(),
        &[jw as usize],
    );
    let mut wi_w = FortranArray::new(
        &si.get_data()[ix(kwtop)..ix(kwtop) + jw as usize].to_vec(),
        &[jw as usize],
    );
    let infqr = match kit.laqr4 {
        Some((laqr4, _)) => {
            let nmin = ilaenv(12, "DLAQRX", "SV", jw, 1, jw, lwork);
            if jw > nmin {
                laqr4(
                    true, true, jw, 1, jw, t, ldt, &mut wr_w, &mut wi_w, 1, jw, v, ldv, work,
                )?
            } else {
                (kit.lahqr)(
                    true, true, jw, 1, jw, t, ldt, &mut wr_w, &mut wi_w, 1, jw, v, ldv,
                )?
            }
        }
        None => (kit.lahqr)(
            true, true, jw, 1, jw, t, ldt, &mut wr_w, &mut wi_w, 1, jw, v, ldv,
        )?,
    };
    sr.get_data_mut()[ix(kwtop)..ix(kwtop) + jw as usize].copy_from_slice(wr_w.get_data());
    si.get_data_mut()[ix(kwtop)..ix(kwtop) + jw as usize].copy_from_slice(wi_w.get_data());

    // ==== DTREXC needs a clean margin near the diagonal ====
    {
        let td = t.get_data_mut();
        for j in 1..=jw - 3 {
            td[it(j + 2, j)] = zero;
            td[it(j + 3, j)] = zero;
        }
        if jw > 2 {
            td[it(jw, jw - 2)] = zero;
        }
    }

    // ==== Deflation detection loop ====
    *ns = jw;
    let mut ilst = infqr + 1;
    while ilst <= *ns {
        let tdr = t.get_data();
        let vdr = v.get_data();
        let bulge = if *ns == 1 {
            false
        } else {
            tdr[it(*ns, *ns - 1)] != zero
        };
        if !bulge {
            // ==== Real eigenvalue ====
            let mut foo = tdr[it(*ns, *ns)].abs();
            if foo == zero {
                foo = s.abs();
            }
            if (s * vdr[iv(1, *ns)]).abs() <= smlnum.gmax(ulp * foo) {
                // ==== Deflatable ====
                *ns -= 1;
            } else {
                // ==== Undeflatable. Move it up out of the way. (DTREXC can
                // not fail in this case.) ====
                let mut ifst = *ns;
                (kit.trexc)(
                    Compz::Update,
                    jw,
                    t,
                    ldt,
                    v,
                    ldv,
                    &mut ifst,
                    &mut ilst,
                    work,
                )?;
                ilst += 1;
            }
        } else {
            // ==== Complex conjugate pair ====
            let mut foo = tdr[it(*ns, *ns)].abs()
                + tdr[it(*ns, *ns - 1)].abs().sqrt() * tdr[it(*ns - 1, *ns)].abs().sqrt();
            if foo == zero {
                foo = s.abs();
            }
            if (s * vdr[iv(1, *ns)])
                .abs()
                .max((s * vdr[iv(1, *ns - 1)]).abs())
                <= smlnum.gmax(ulp * foo)
            {
                // ==== Deflatable ====
                *ns -= 2;
            } else {
                // ==== Undeflatable. Move them up out of the way. Fortunately,
                // DTREXC does the right thing with ILST in this case. ====
                let mut ifst = *ns;
                (kit.trexc)(
                    Compz::Update,
                    jw,
                    t,
                    ldt,
                    v,
                    ldv,
                    &mut ifst,
                    &mut ilst,
                    work,
                )?;
                ilst += 2;
            }
        }
    }

    // ==== Return to Hessenberg form ====
    if *ns == 0 {
        s = zero;
    }
    if *ns < jw {
        // ==== sorting diagonal blocks of T improves accuracy for graded
        // matrices. Bubble sort deals well with exchange failures. ====
        let mut sorted = false;
        let mut i = *ns + 1;
        loop {
            if sorted {
                break;
            }
            sorted = true;
            let kend = i - 1;
            i = infqr + 1;
            let tdr = t.get_data();
            let mut k = if i == *ns || tdr[it(i + 1, i)] == zero {
                i + 1
            } else {
                i + 2
            };
            while k <= kend {
                let tdr = t.get_data();
                let evi = if k == i + 1 {
                    tdr[it(i, i)].abs()
                } else {
                    tdr[it(i, i)].abs()
                        + tdr[it(i + 1, i)].abs().sqrt() * tdr[it(i, i + 1)].abs().sqrt()
                };
                let evk = if k == kend || tdr[it(k + 1, k)] == zero {
                    tdr[it(k, k)].abs()
                } else {
                    tdr[it(k, k)].abs()
                        + tdr[it(k + 1, k)].abs().sqrt() * tdr[it(k, k + 1)].abs().sqrt()
                };
                if evi >= evk {
                    i = k;
                } else {
                    sorted = false;
                    let mut ifst = i;
                    let mut ilst2 = k;
                    let info = (kit.trexc)(
                        Compz::Update,
                        jw,
                        t,
                        ldt,
                        v,
                        ldv,
                        &mut ifst,
                        &mut ilst2,
                        work,
                    )?;
                    i = if info == 0 { ilst2 } else { k };
                }
                let tdr = t.get_data();
                k = if i == kend || tdr[it(i + 1, i)] == zero {
                    i + 1
                } else {
                    i + 2
                };
            }
        }
    }

    // ==== Restore shift/eigenvalue array from T ====
    {
        let td = t.get_data();
        let (srd, sid) = (sr.get_data_mut(), si.get_data_mut());
        let mut i = jw;
        while i >= infqr + 1 {
            if i == infqr + 1 {
                srd[ix(kwtop + i - 1)] = td[it(i, i)];
                sid[ix(kwtop + i - 1)] = zero;
                i -= 1;
            } else if td[it(i, i - 1)] == zero {
                srd[ix(kwtop + i - 1)] = td[it(i, i)];
                sid[ix(kwtop + i - 1)] = zero;
                i -= 1;
            } else {
                let (mut aa, mut cc, mut bb, mut dd) = (
                    td[it(i - 1, i - 1)],
                    td[it(i, i - 1)],
                    td[it(i - 1, i)],
                    td[it(i, i)],
                );
                let (mut r1r, mut r1i, mut r2r, mut r2i, mut cs, mut sn) =
                    (zero, zero, zero, zero, zero, zero);
                (kit.lanv2)(
                    &mut aa, &mut bb, &mut cc, &mut dd, &mut r1r, &mut r1i, &mut r2r, &mut r2i,
                    &mut cs, &mut sn,
                );
                srd[ix(kwtop + i - 2)] = r1r;
                sid[ix(kwtop + i - 2)] = r1i;
                srd[ix(kwtop + i - 1)] = r2r;
                sid[ix(kwtop + i - 1)] = r2i;
                i -= 2;
            }
        }
    }

    if *ns < jw || s == zero {
        if *ns > 1 && s != zero {
            // ==== Reflect spike back into lower triangle ====
            {
                let vd = v.get_data();
                let wd = work.get_data_mut();
                for q in 0..*ns as usize {
                    wd[q] = vd[iv(1, 1) + q * ldv_u];
                }
            }
            let mut beta = work.get_data()[0];
            let mut x = FortranArray::new(
                &work.get_data()[1..*ns as usize].to_vec(),
                &[(*ns - 1) as usize],
            );
            let mut tau = zero;
            (kit.larfg)(*ns, &mut beta, &mut x, 1, &mut tau);
            work.get_data_mut()[1..*ns as usize].copy_from_slice(x.get_data());
            // dlaset('L', jw-2, jw-2, 0, 0, T(3,1), ldt)
            {
                let td = t.get_data_mut();
                for c in 1..=jw - 2 {
                    for r in c..=jw - 2 {
                        td[it(2 + r, c)] = zero;
                    }
                }
            }
            let vvec =
                FortranArray::new(&work.get_data()[..*ns as usize].to_vec(), &[*ns as usize]);
            // dlarf1f('L', ns, jw, WORK, 1, tau, T, ldt, WORK(jw+1))
            apply_larf1f(
                kit,
                Side::Left,
                *ns,
                jw,
                &vvec,
                tau,
                t.get_data_mut(),
                0,
                ldt_u,
                work,
                jw as usize,
            )?;
            apply_larf1f(
                kit,
                Side::Right,
                *ns,
                *ns,
                &vvec,
                tau,
                t.get_data_mut(),
                0,
                ldt_u,
                work,
                jw as usize,
            )?;
            apply_larf1f(
                kit,
                Side::Right,
                jw,
                *ns,
                &vvec,
                tau,
                v.get_data_mut(),
                0,
                ldv_u,
                work,
                jw as usize,
            )?;
            // dgehrd(jw, 1, ns, T, ldt, WORK, WORK(jw+1), lwork-jw, info)
            let mut tauw =
                FortranArray::new(&work.get_data()[..jw as usize].to_vec(), &[jw as usize]);
            // GEHRD/ORMHR only look at LWORK to choose their block size, and the optimal
            // workspace is below N*64 + 65*64: more room changes nothing, so do not copy it
            let tail_len = (lwork - jw).min(jw * 64 + 65 * 64).max(1) as usize;
            let mut tail = FortranArray::new(
                &work.get_data()[jw as usize..jw as usize + tail_len].to_vec(),
                &[tail_len],
            );
            (kit.gehrd)(jw, 1, *ns, t, ldt, &mut tauw, &mut tail)?;
            work.get_data_mut()[..jw as usize].copy_from_slice(tauw.get_data());
            work.get_data_mut()[jw as usize..jw as usize + tail_len]
                .copy_from_slice(tail.get_data());
        }

        // ==== Copy updated reduced window into place ====
        if kwtop > 1 {
            hd[ih(kwtop, kwtop - 1)] = s * v.get_data()[iv(1, 1)];
        }
        {
            let td = t.get_data();
            for c in 1..=jw {
                for r in 1..=c {
                    hd[ih(kwtop + r - 1, kwtop + c - 1)] = td[it(r, c)];
                }
            }
            for q in 0..(jw - 1) {
                hd[ih(kwtop + 1 + q, kwtop + q)] = td[it(2 + q, 1 + q)];
            }
        }

        // ==== Accumulate orthogonal matrix in order update H and Z, if
        // requested. ====
        if *ns > 1 && s != zero {
            let tauw = FortranArray::new(&work.get_data()[..jw as usize].to_vec(), &[jw as usize]);
            // GEHRD/ORMHR only look at LWORK to choose their block size, and the optimal
            // workspace is below N*64 + 65*64: more room changes nothing, so do not copy it
            let tail_len = (lwork - jw).min(jw * 64 + 65 * 64).max(1) as usize;
            let mut tail = FortranArray::new(
                &work.get_data()[jw as usize..jw as usize + tail_len].to_vec(),
                &[tail_len],
            );
            (kit.ormhr)(
                Side::Right,
                Trans::NoTranspose,
                jw,
                *ns,
                1,
                *ns,
                t,
                ldt,
                &tauw,
                v,
                ldv,
                &mut tail,
            )?;
            work.get_data_mut()[jw as usize..jw as usize + tail_len]
                .copy_from_slice(tail.get_data());
        }

        // ==== Update vertical slab in H ====
        let ltop = if wantt { 1 } else { ktop };
        let mut krow = ltop;
        while krow <= kwtop - 1 {
            let kln = nv.min(kwtop - krow);
            gemm_into(
                kit,
                (Trans::NoTranspose, Trans::NoTranspose),
                (kln, jw, jw),
                (hd, ih(krow, kwtop), ldh_u),
                (v.get_data(), 0, ldv_u),
                (wv.get_data_mut(), 0, ldwv_u),
            )?;
            // dlacpy('A', kln, jw, WV, ldwv, H(krow,kwtop), ldh)
            for c in 0..jw as usize {
                for r in 0..kln as usize {
                    hd[ih(krow, kwtop) + r + c * ldh_u] = wv.get_data()[r + c * ldwv_u];
                }
            }
            krow += nv;
        }

        // ==== Update horizontal slab in H ====
        if wantt {
            let mut kcol = kbot + 1;
            while kcol <= n {
                let kln = nh.min(n - kcol + 1);
                gemm_into(
                    kit,
                    (Trans::ConjugateTranspose, Trans::NoTranspose),
                    (jw, kln, jw),
                    (v.get_data(), 0, ldv_u),
                    (hd, ih(kwtop, kcol), ldh_u),
                    (t.get_data_mut(), 0, ldt_u),
                )?;
                for c in 0..kln as usize {
                    for r in 0..jw as usize {
                        hd[ih(kwtop, kcol) + r + c * ldh_u] = t.get_data()[r + c * ldt_u];
                    }
                }
                kcol += nh;
            }
        }

        // ==== Update vertical slab in Z ====
        if wantz {
            let mut krow = iloz;
            while krow <= ihiz {
                let kln = nv.min(ihiz - krow + 1);
                gemm_into(
                    kit,
                    (Trans::NoTranspose, Trans::NoTranspose),
                    (kln, jw, jw),
                    (zd, iz(krow, kwtop), ldz_u),
                    (v.get_data(), 0, ldv_u),
                    (wv.get_data_mut(), 0, ldwv_u),
                )?;
                for c in 0..jw as usize {
                    for r in 0..kln as usize {
                        zd[iz(krow, kwtop) + r + c * ldz_u] = wv.get_data()[r + c * ldwv_u];
                    }
                }
                krow += nv;
            }
        }
    }

    // ==== Return the number of deflations ... ====
    *nd = jw - *ns;
    // ==== ... and the number of shifts. (Subtracting INFQR from the spike
    // length takes care of the case of a rare QR failure while calculating
    // eigenvalues of the deflation window.) ====
    *ns -= infqr;
    // ==== Return optimal workspace. ====
    work.get_data_mut()[0] = as_r(lwkopt);
    Ok(())
}

/// `LARF1F( side, m, n, v, 1, tau, C, ldc, WORK( off+1 ) )` with `C` the
/// `m x n` block of `data` at `coff`.
#[allow(clippy::too_many_arguments, clippy::cast_sign_loss)]
fn apply_larf1f<R: RealScalar>(
    kit: &Kit<R>,
    side: Side,
    m: i32,
    n: i32,
    v: &Fa<R>,
    tau: R,
    data: &mut [R],
    coff: usize,
    ld: usize,
    work: &mut Fa<R>,
    woff: usize,
) -> Result<()> {
    let mut c = block(data, coff, ld, m as usize, n as usize);
    // LARF1F's workspace is N long from the left, M long from the right
    let need = if side == Side::Left { n } else { m }.max(1) as usize;
    let len = (work.get_data().len() - woff).min(need);
    let mut w = FortranArray::new(&work.get_data()[woff..woff + len], &[len.max(1)]);
    (kit.larf1f)(side, m, n, v, 1, tau, &mut c, m.max(1), &mut w)?;
    put_block(data, coff, ld, m as usize, n as usize, &c);
    work.get_data_mut()[woff..woff + len].copy_from_slice(&w.get_data()[..len]);
    Ok(())
}

// ---------------------------------------------------------------- complex ---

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
/// `claqr4`/`claqr0`: the complex `lahqr` interface plus a workspace.
pub(crate) type CLahqr13<T> = fn(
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
    &mut Fa<T>,
) -> Result<i32>;
type CGehrd<T> = fn(i32, i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>;
type COrmhr<T> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    i32,
    &Fa<T>,
    i32,
    &Fa<T>,
    &mut Fa<T>,
    i32,
    &mut Fa<T>,
) -> Result<()>;
type CTrexc<T> = fn(Compz, i32, &mut Fa<T>, i32, &mut Fa<T>, i32, i32, i32) -> Result<()>;

#[derive(Clone, Copy)]
pub(crate) struct CKit<T: Number, R: RealScalar> {
    pub safmin: R,
    pub ulp: R,
    pub gehrd: CGehrd<T>,
    pub gehrd_ws: fn(i32, i32, i32) -> i32,
    pub ormhr: COrmhr<T>,
    pub ormhr_ws: fn(Side, Trans, i32, i32, i32, i32) -> i32,
    pub lahqr: CLahqr<T>,
    pub laqr4: Option<(CLahqr13<T>, fn(i32, i32, i32, bool, bool) -> i32)>,
    pub trexc: CTrexc<T>,
    pub larf1f: crate::gebd2::Larf1f<T>,
    pub larfg: crate::gebd2::Larfg<T>,
    pub gemm: Gemm<T>,
}

macro_rules! claqr2_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lam:ident, $gehrd:ident,
     $gehrd_ws:ident, $ormhr:ident, $ormhr_ws:ident, $lahqr:ident, $laqr4:expr, $trexc:ident,
     $larf1f:ident, $larfg:ident, $gemm:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            n: i32,
            ktop: i32,
            kbot: i32,
            nw: i32,
            h: &mut FortranArray<$t>,
            ldh: i32,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
            ns: &mut i32,
            nd: &mut i32,
            sh: &mut FortranArray<$t>,
            v: &mut FortranArray<$t>,
            ldv: i32,
            nh: i32,
            t: &mut FortranArray<$t>,
            ldt: i32,
            nv: i32,
            wv: &mut FortranArray<$t>,
            ldwv: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let kit = CKit::<$t, $r> {
                safmin: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                gehrd: $gehrd,
                gehrd_ws: $gehrd_ws,
                ormhr: $ormhr,
                ormhr_ws: $ormhr_ws,
                lahqr: $lahqr,
                laqr4: $laqr4,
                trexc: $trexc,
                larf1f: $larf1f,
                larfg: $larfg,
                gemm: $gemm,
            };
            laqr2_complex(
                wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, ns, nd, sh, v, ldv,
                nh, t, ldt, nv, wv, ldwv, work, &kit,
            )
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(ktop: i32, kbot: i32, nw: i32) -> i32 {
            let kit = CKit::<$t, $r> {
                safmin: 0.0,
                ulp: 0.0,
                gehrd: $gehrd,
                gehrd_ws: $gehrd_ws,
                ormhr: $ormhr,
                ormhr_ws: $ormhr_ws,
                lahqr: $lahqr,
                laqr4: $laqr4,
                trexc: $trexc,
                larf1f: $larf1f,
                larfg: $larfg,
                gemm: $gemm,
            };
            clwkopt(&kit, ktop, kbot, nw)
        }
    };
}

claqr2_wrapper!(
    /// Complex Single Precision implementation of `laqr2`
    claqr2,
    claqr2_work_size,
    Complex<f32>,
    f32,
    slamch,
    cgehrd,
    cgehrd_work_size,
    cunmhr,
    cunmhr_work_size,
    clahqr,
    None,
    ctrexc,
    clarf1f,
    clarfg,
    cgemm
);
claqr2_wrapper!(
    /// Complex Double Precision implementation of `laqr2`
    zlaqr2,
    zlaqr2_work_size,
    Complex<f64>,
    f64,
    dlamch,
    zgehrd,
    zgehrd_work_size,
    zunmhr,
    zunmhr_work_size,
    zlahqr,
    None,
    ztrexc,
    zlarf1f,
    zlarfg,
    zgemm
);
claqr2_wrapper!(
    /// Complex Single Precision implementation of `laqr3`
    claqr3,
    claqr3_work_size,
    Complex<f32>,
    f32,
    slamch,
    cgehrd,
    cgehrd_work_size,
    cunmhr,
    cunmhr_work_size,
    clahqr,
    Some((claqr4, claqr4_work_size)),
    ctrexc,
    clarf1f,
    clarfg,
    cgemm
);
claqr2_wrapper!(
    /// Complex Double Precision implementation of `laqr3`
    zlaqr3,
    zlaqr3_work_size,
    Complex<f64>,
    f64,
    dlamch,
    zgehrd,
    zgehrd_work_size,
    zunmhr,
    zunmhr_work_size,
    zlahqr,
    Some((zlaqr4, zlaqr4_work_size)),
    ztrexc,
    zlarf1f,
    zlarfg,
    zgemm
);

fn clwkopt<T: Scalar<Real = R> + Number, R: RealScalar>(
    kit: &CKit<T, R>,
    ktop: i32,
    kbot: i32,
    nw: i32,
) -> i32 {
    let jw = nw.min(kbot - ktop + 1);
    if jw <= 2 {
        1
    } else {
        let lwk1 = (kit.gehrd_ws)(jw, 1, jw - 1);
        let lwk2 = (kit.ormhr_ws)(Side::Right, Trans::NoTranspose, jw, jw, 1, jw - 1);
        match kit.laqr4 {
            Some((_, ws)) => {
                let lwk3 = ws(jw, 1, jw, true, true);
                (jw + lwk1.max(lwk2)).max(lwk3)
            }
            None => jw + lwk1.max(lwk2),
        }
    }
}

/// Complex counterpart of [`gemm_into`].
#[allow(clippy::too_many_arguments)]
fn cgemm_into<T: Scalar<Real = R> + Number, R: RealScalar>(
    gemm: Gemm<T>,
    (ta, tb): (Trans, Trans),
    (m, n, k): (i32, i32, i32),
    (a, aoff, lda): (&[T], usize, usize),
    (b, boff, ldb): (&[T], usize, usize),
    (out, ooff, ldo): (&mut [T], usize, usize),
) -> Result<()> {
    let (zero, one) = (T::zero(), T::one());
    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let (arows, acols) = if ta == Trans::NoTranspose {
        (mu, ku)
    } else {
        (ku, mu)
    };
    let (brows, bcols) = if tb == Trans::NoTranspose {
        (ku, nu)
    } else {
        (nu, ku)
    };
    let am = block(a, aoff, lda, arows, acols);
    let bm = block(b, boff, ldb, brows, bcols);
    let mut cm = FortranArray::new(&vec![zero; mu.max(1) * nu.max(1)], &[mu.max(1), nu.max(1)]);
    gemm(
        ta,
        tb,
        m,
        n,
        k,
        one,
        &am,
        arows.max(1) as i32,
        &bm,
        brows.max(1) as i32,
        zero,
        &mut cm,
        mu.max(1) as i32,
    )?;
    for c in 0..nu {
        for r in 0..mu {
            out[ooff + r + c * ldo] = cm.get_data()[r + c * mu.max(1)];
        }
    }
    Ok(())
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
fn laqr2_complex<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    wantt: bool,
    wantz: bool,
    n: i32,
    ktop: i32,
    kbot: i32,
    nw: i32,
    h: &mut Fa<T>,
    ldh: i32,
    iloz: i32,
    ihiz: i32,
    z: &mut Fa<T>,
    ldz: i32,
    ns: &mut i32,
    nd: &mut i32,
    sh: &mut Fa<T>,
    v: &mut Fa<T>,
    ldv: i32,
    nh: i32,
    t: &mut Fa<T>,
    ldt: i32,
    nv: i32,
    wv: &mut Fa<T>,
    ldwv: i32,
    work: &mut Fa<T>,
    kit: &CKit<T, R>,
) -> Result<()> {
    let (zero, one) = (T::zero(), T::one());
    let rzero = R::zero();
    let cabs1 = |x: T| x.abs1();
    let lwork = work.get_data().len() as i32;
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));

    // ==== Estimate optimal workspace. ====
    let lwkopt = clwkopt(kit, ktop, kbot, nw);

    *ns = 0;
    *nd = 0;
    work.get_data_mut()[0] = one;
    if ktop > kbot {
        return Ok(());
    }
    if nw < 1 {
        return Ok(());
    }

    // ==== Machine constants ====
    let ulp = kit.ulp;
    let smlnum = kit.safmin * (R::from(f64::from(n)).expect("n") / ulp);

    // ==== Setup deflation window ====
    let jw = nw.min(kbot - ktop + 1);
    let kwtop = kbot - jw + 1;
    let (ldh_u, ldz_u, ldv_u, ldt_u, ldwv_u) = (
        ldh as usize,
        ldz as usize,
        ldv as usize,
        ldt as usize,
        ldwv as usize,
    );
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let iz = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldz_u;
    let iv = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldv_u;
    let it = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldt_u;
    let ix = |i: i32| (i - 1) as usize;
    let hd = h.get_data_mut();
    let zd = z.get_data_mut();

    let mut s = if kwtop == ktop {
        zero
    } else {
        hd[ih(kwtop, kwtop - 1)]
    };

    if kbot == kwtop {
        // ==== 1-by-1 deflation window: not much to do ====
        sh.get_data_mut()[ix(kwtop)] = hd[ih(kwtop, kwtop)];
        *ns = 1;
        *nd = 0;
        if cabs1(s) <= smlnum.gmax(ulp * cabs1(hd[ih(kwtop, kwtop)])) {
            *ns = 0;
            *nd = 1;
            if kwtop > ktop {
                hd[ih(kwtop, kwtop - 1)] = zero;
            }
        }
        work.get_data_mut()[0] = one;
        return Ok(());
    }

    // ==== Convert to spike-triangular form. ====
    {
        let td = t.get_data_mut();
        for c in 1..=jw {
            for r in 1..=c {
                td[it(r, c)] = hd[ih(kwtop + r - 1, kwtop + c - 1)];
            }
        }
        for q in 0..(jw - 1) {
            td[it(2 + q, 1 + q)] = hd[ih(kwtop + 1 + q, kwtop + q)];
        }
        let vd = v.get_data_mut();
        for c in 1..=jw {
            for r in 1..=jw {
                vd[iv(r, c)] = if r == c { one } else { zero };
            }
        }
    }
    let mut sh_w = FortranArray::new(
        &sh.get_data()[ix(kwtop)..ix(kwtop) + jw as usize].to_vec(),
        &[jw as usize],
    );
    let infqr = match kit.laqr4 {
        Some((laqr4, _)) => {
            let nmin = ilaenv(12, "ZLAQRX", "SV", jw, 1, jw, lwork);
            if jw > nmin {
                laqr4(
                    true, true, jw, 1, jw, t, ldt, &mut sh_w, 1, jw, v, ldv, work,
                )?
            } else {
                (kit.lahqr)(true, true, jw, 1, jw, t, ldt, &mut sh_w, 1, jw, v, ldv)?
            }
        }
        None => (kit.lahqr)(true, true, jw, 1, jw, t, ldt, &mut sh_w, 1, jw, v, ldv)?,
    };
    sh.get_data_mut()[ix(kwtop)..ix(kwtop) + jw as usize].copy_from_slice(sh_w.get_data());

    // ==== Deflation detection loop ====
    *ns = jw;
    let mut ilst = infqr + 1;
    for _knt in infqr + 1..=jw {
        let mut foo = cabs1(t.get_data()[it(*ns, *ns)]);
        if foo == rzero {
            foo = cabs1(s);
        }
        if cabs1(s) * cabs1(v.get_data()[iv(1, *ns)]) <= smlnum.gmax(ulp * foo) {
            // ==== Deflatable ====
            *ns -= 1;
        } else {
            // ==== Undeflatable. Move it up out of the way. (ZTREXC can not
            // fail in this case.) ====
            let ifst = *ns;
            (kit.trexc)(Compz::Update, jw, t, ldt, v, ldv, ifst, ilst)?;
            ilst += 1;
        }
    }

    // ==== Return to Hessenberg form ====
    if *ns == 0 {
        s = zero;
    }
    if *ns < jw {
        // ==== sorting the diagonal of T improves accuracy for graded
        // matrices. ====
        for i in infqr + 1..=*ns {
            let mut ifst = i;
            for j in i + 1..=*ns {
                let td = t.get_data();
                if cabs1(td[it(j, j)]) > cabs1(td[it(ifst, ifst)]) {
                    ifst = j;
                }
            }
            let ilst = i;
            if ifst != ilst {
                (kit.trexc)(Compz::Update, jw, t, ldt, v, ldv, ifst, ilst)?;
            }
        }
    }

    // ==== Restore shift/eigenvalue array from T ====
    for i in infqr + 1..=jw {
        sh.get_data_mut()[ix(kwtop + i - 1)] = t.get_data()[it(i, i)];
    }

    if *ns < jw || s == zero {
        if *ns > 1 && s != zero {
            // ==== Reflect spike back into lower triangle ====
            {
                let vd = v.get_data();
                let wd = work.get_data_mut();
                for q in 0..*ns as usize {
                    wd[q] = vd[iv(1, 1) + q * ldv_u];
                }
                for q in 0..*ns as usize {
                    wd[q] = wd[q].conjugate();
                }
            }
            let mut alpha = work.get_data()[0];
            let mut x = FortranArray::new(
                &work.get_data()[1..*ns as usize].to_vec(),
                &[(*ns - 1) as usize],
            );
            let mut tau = zero;
            (kit.larfg)(*ns, &mut alpha, &mut x, 1, &mut tau);
            work.get_data_mut()[0] = alpha;
            work.get_data_mut()[1..*ns as usize].copy_from_slice(x.get_data());
            {
                let td = t.get_data_mut();
                for c in 1..=jw - 2 {
                    for r in c..=jw - 2 {
                        td[it(2 + r, c)] = zero;
                    }
                }
            }
            let vvec =
                FortranArray::new(&work.get_data()[..*ns as usize].to_vec(), &[*ns as usize]);
            capply_larf1f(
                kit,
                Side::Left,
                *ns,
                jw,
                &vvec,
                tau.conjugate(),
                t.get_data_mut(),
                0,
                ldt_u,
                work,
                jw as usize,
            )?;
            capply_larf1f(
                kit,
                Side::Right,
                *ns,
                *ns,
                &vvec,
                tau,
                t.get_data_mut(),
                0,
                ldt_u,
                work,
                jw as usize,
            )?;
            capply_larf1f(
                kit,
                Side::Right,
                jw,
                *ns,
                &vvec,
                tau,
                v.get_data_mut(),
                0,
                ldv_u,
                work,
                jw as usize,
            )?;
            let mut tauw =
                FortranArray::new(&work.get_data()[..jw as usize].to_vec(), &[jw as usize]);
            // GEHRD/ORMHR only look at LWORK to choose their block size, and the optimal
            // workspace is below N*64 + 65*64: more room changes nothing, so do not copy it
            let tail_len = (lwork - jw).min(jw * 64 + 65 * 64).max(1) as usize;
            let mut tail = FortranArray::new(
                &work.get_data()[jw as usize..jw as usize + tail_len].to_vec(),
                &[tail_len],
            );
            (kit.gehrd)(jw, 1, *ns, t, ldt, &mut tauw, &mut tail)?;
            work.get_data_mut()[..jw as usize].copy_from_slice(tauw.get_data());
            work.get_data_mut()[jw as usize..jw as usize + tail_len]
                .copy_from_slice(tail.get_data());
        }

        // ==== Copy updated reduced window into place ====
        if kwtop > 1 {
            hd[ih(kwtop, kwtop - 1)] = s * v.get_data()[iv(1, 1)].conjugate();
        }
        {
            let td = t.get_data();
            for c in 1..=jw {
                for r in 1..=c {
                    hd[ih(kwtop + r - 1, kwtop + c - 1)] = td[it(r, c)];
                }
            }
            for q in 0..(jw - 1) {
                hd[ih(kwtop + 1 + q, kwtop + q)] = td[it(2 + q, 1 + q)];
            }
        }

        // ==== Accumulate orthogonal matrix in order update H and Z, if
        // requested. ====
        if *ns > 1 && s != zero {
            let tauw = FortranArray::new(&work.get_data()[..jw as usize].to_vec(), &[jw as usize]);
            // GEHRD/ORMHR only look at LWORK to choose their block size, and the optimal
            // workspace is below N*64 + 65*64: more room changes nothing, so do not copy it
            let tail_len = (lwork - jw).min(jw * 64 + 65 * 64).max(1) as usize;
            let mut tail = FortranArray::new(
                &work.get_data()[jw as usize..jw as usize + tail_len].to_vec(),
                &[tail_len],
            );
            (kit.ormhr)(
                Side::Right,
                Trans::NoTranspose,
                jw,
                *ns,
                1,
                *ns,
                t,
                ldt,
                &tauw,
                v,
                ldv,
                &mut tail,
            )?;
            work.get_data_mut()[jw as usize..jw as usize + tail_len]
                .copy_from_slice(tail.get_data());
        }

        // ==== Update vertical slab in H ====
        let ltop = if wantt { 1 } else { ktop };
        let mut krow = ltop;
        while krow <= kwtop - 1 {
            let kln = nv.min(kwtop - krow);
            cgemm_into::<T, R>(
                kit.gemm,
                (Trans::NoTranspose, Trans::NoTranspose),
                (kln, jw, jw),
                (hd, ih(krow, kwtop), ldh_u),
                (v.get_data(), 0, ldv_u),
                (wv.get_data_mut(), 0, ldwv_u),
            )?;
            for c in 0..jw as usize {
                for r in 0..kln as usize {
                    hd[ih(krow, kwtop) + r + c * ldh_u] = wv.get_data()[r + c * ldwv_u];
                }
            }
            krow += nv;
        }

        // ==== Update horizontal slab in H ====
        if wantt {
            let mut kcol = kbot + 1;
            while kcol <= n {
                let kln = nh.min(n - kcol + 1);
                cgemm_into::<T, R>(
                    kit.gemm,
                    (Trans::ConjugateTranspose, Trans::NoTranspose),
                    (jw, kln, jw),
                    (v.get_data(), 0, ldv_u),
                    (hd, ih(kwtop, kcol), ldh_u),
                    (t.get_data_mut(), 0, ldt_u),
                )?;
                for c in 0..kln as usize {
                    for r in 0..jw as usize {
                        hd[ih(kwtop, kcol) + r + c * ldh_u] = t.get_data()[r + c * ldt_u];
                    }
                }
                kcol += nh;
            }
        }

        // ==== Update vertical slab in Z ====
        if wantz {
            let mut krow = iloz;
            while krow <= ihiz {
                let kln = nv.min(ihiz - krow + 1);
                cgemm_into::<T, R>(
                    kit.gemm,
                    (Trans::NoTranspose, Trans::NoTranspose),
                    (kln, jw, jw),
                    (zd, iz(krow, kwtop), ldz_u),
                    (v.get_data(), 0, ldv_u),
                    (wv.get_data_mut(), 0, ldwv_u),
                )?;
                for c in 0..jw as usize {
                    for r in 0..kln as usize {
                        zd[iz(krow, kwtop) + r + c * ldz_u] = wv.get_data()[r + c * ldwv_u];
                    }
                }
                krow += nv;
            }
        }
    }

    // ==== Return the number of deflations ... ====
    *nd = jw - *ns;
    // ==== ... and the number of shifts. ====
    *ns -= infqr;
    // ==== Return optimal workspace. ====
    work.get_data_mut()[0] = as_t(lwkopt);
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::cast_sign_loss)]
fn capply_larf1f<T: Scalar<Real = R> + Number, R: RealScalar>(
    kit: &CKit<T, R>,
    side: Side,
    m: i32,
    n: i32,
    v: &Fa<T>,
    tau: T,
    data: &mut [T],
    coff: usize,
    ld: usize,
    work: &mut Fa<T>,
    woff: usize,
) -> Result<()> {
    let mut c = block(data, coff, ld, m as usize, n as usize);
    // LARF1F's workspace is N long from the left, M long from the right
    let need = if side == Side::Left { n } else { m }.max(1) as usize;
    let len = (work.get_data().len() - woff).min(need);
    let mut w = FortranArray::new(&work.get_data()[woff..woff + len], &[len.max(1)]);
    (kit.larf1f)(side, m, n, v, 1, tau, &mut c, m.max(1), &mut w)?;
    put_block(data, coff, ld, m as usize, n as usize, &c);
    work.get_data_mut()[woff..woff + len].copy_from_slice(&w.get_data()[..len]);
    Ok(())
}
