//! Bulge-chasing kernels of the two-stage tridiagonalization.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Each call applies one of three kernels of the bulge-chasing sweep that
//! reduces a symmetric (Hermitian) band matrix to tridiagonal form:
//! `ttype = 1` creates the reflector of a sweep, `ttype = 3` applies a
//! reflector from both sides to a diagonal block, `ttype = 2` applies it to the
//! off-diagonal block and creates the next one.
//!
//! # Arguments
//! See the reference documentation. The band matrix `a` has leading dimension
//! `lda` (`>= 2*nb + 1` for the upper, `>= nb + 1`... as in the callers).
//!
//! # Errors
//! No arguments are validated (as in the reference).

#![allow(
    clippy::too_long_first_doc_paragraph,
    clippy::collapsible_if,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::helpers::win::{mwview, rview};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larfx::{clarfx_m, dlarfx_m, slarfx_m, zlarfx_m};
use crate::larfy::{clarfy_m, dlarfy_m, slarfy_m, zlarfy_m};
use crate::larre::{put, sub};
use crate::options::{Side, Uplo};

type Fa<T> = FortranArray<T>;
type Larfg<T> = fn(i32, &mut T, &mut Fa<T>, i32, &mut T);
type Larfx<T> = fn(Side, i32, i32, &MatRef<'_, T>, T, &mut MatMut<'_, T>, i32, &mut MatMut<'_, T>);
type Larfy<T> = fn(Uplo, i32, &MatRef<'_, T>, i32, T, &mut MatMut<'_, T>, i32, &mut MatMut<'_, T>);

macro_rules! sb2st_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $larfg:ident, $larfx:ident, $larfy:ident, $conj:expr) => {
        $(#[$doc])*
        pub fn $name(
            uplo: Uplo,
            wantz: bool,
            ttype: i32,
            st: i32,
            ed: i32,
            sweep: i32,
            n: i32,
            nb: i32,
            ib: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            v: &mut FortranArray<$t>,
            tau: &mut FortranArray<$t>,
            ldvt: i32,
            work: &mut FortranArray<$t>,
        ) {
            // The kernel addresses `V` and `TAU` through one array.
            let (nt, nv) = (tau.get_data().len(), v.get_data().len());
            let mut joined: Vec<$t> = tau.get_data().to_vec();
            joined.extend_from_slice(v.get_data());
            let mut vt = FortranArray::new(&joined, &[nt + nv]);
            sb2st_kernels(
                uplo, wantz, ttype, st, ed, sweep, n, nb, ib, a, lda, &mut vt, nt as i32, 0, ldvt,
                work, $larfg, $larfx, $larfy, $conj,
            );
            tau.get_data_mut().copy_from_slice(&vt.get_data()[..nt]);
            v.get_data_mut().copy_from_slice(&vt.get_data()[nt..]);
        }
    };
}

sb2st_wrapper!(
    /// Real Single Precision implementation of `sb2st_kernels`
    ssb2st_kernels,
    f32,
    slarfg,
    slarfx_m,
    slarfy_m,
    |x: f32| x
);
sb2st_wrapper!(
    /// Real Double Precision implementation of `sb2st_kernels`
    dsb2st_kernels,
    f64,
    dlarfg,
    dlarfx_m,
    dlarfy_m,
    |x: f64| x
);
sb2st_wrapper!(
    /// Complex Single Precision implementation of `hb2st_kernels`
    chb2st_kernels,
    Complex<f32>,
    clarfg,
    clarfx_m,
    clarfy_m,
    |x: Complex<f32>| x.conj()
);
sb2st_wrapper!(
    /// Complex Double Precision implementation of `hb2st_kernels`
    zhb2st_kernels,
    Complex<f64>,
    zlarfg,
    zlarfx_m,
    zlarfy_m,
    |x: Complex<f64>| x.conj()
);

pub(crate) fn sb2st_kernels<T: Number + Scalar>(
    uplo: Uplo,
    _wantz: bool,
    ttype: i32,
    st: i32,
    ed: i32,
    sweep: i32,
    n: i32,
    nb: i32,
    _ib: i32,
    a: &mut Fa<T>,
    lda: i32,
    vt: &mut Fa<T>,
    voff: i32,
    toff: i32,
    _ldvt: i32,
    work: &mut Fa<T>,
    larfg: Larfg<T>,
    larfx: Larfx<T>,
    larfy: Larfy<T>,
    conj: fn(T) -> T,
) {
    let (zero, one) = (T::zero(), T::one());
    let upper = uplo == Uplo::Upper;
    let (dpos, ofdpos) = if upper { (2 * nb + 1, 2 * nb) } else { (1, 2) };
    let ldc = lda - 1;
    let ai = |i: i32, j: i32| ((i - 1) + (j - 1) * lda) as usize;
    let base = ((sweep - 1) % 2) * n;
    let mut vpos = base + st + voff;
    let mut taupos = base + st + toff;
    // v/tau windows.
    let vwin = |v: &Fa<T>, pos: i32, len: i32| {
        if len < 1 {
            FortranArray::new(&[zero], &[1])
        } else {
            sub(v, pos, len)
        }
    };
    let apply_larfy =
        |a: &mut Fa<T>, v: &Fa<T>, work: &mut Fa<T>, vpos: i32, taupos: i32, lm: i32| {
            let tau = conj(v[taupos]);
            larfy(
                uplo,
                lm,
                &rview(v.get_data(), vpos - 1),
                1,
                tau,
                &mut mwview(a.get_data_mut(), ai(dpos, st) as i32, ldc, lm.max(1)),
                ldc,
                &mut work.as_mat_mut(),
            );
        };
    if upper {
        if ttype == 1 {
            let lm = ed - st + 1;
            vt[vpos] = one;
            for i in 1..lm {
                vt[vpos + i] = conj(a.get_data()[ai(ofdpos - i, st + i)]);
                a.get_data_mut()[ai(ofdpos - i, st + i)] = zero;
            }
            let mut ctmp = conj(a.get_data()[ai(ofdpos, st)]);
            let mut vw = vwin(vt, vpos + 1, lm - 1);
            let mut tw = vt[taupos];
            larfg(lm, &mut ctmp, &mut vw, 1, &mut tw);
            if lm > 1 {
                if lm > 1 {
                    put(vt, vpos + 1, &vw);
                }
            }
            vt[taupos] = tw;
            a.get_data_mut()[ai(ofdpos, st)] = ctmp;
            apply_larfy(a, vt, work, vpos, taupos, lm);
        }
        if ttype == 3 {
            let lm = ed - st + 1;
            apply_larfy(a, vt, work, vpos, taupos, lm);
        }
        if ttype == 2 {
            let j1 = ed + 1;
            let j2 = (ed + nb).min(n);
            let ln = ed - st + 1;
            let lm = j2 - j1 + 1;
            if lm > 0 {
                larfx(
                    Side::Left,
                    ln,
                    lm,
                    &rview(vt.get_data(), vpos - 1),
                    conj(vt[taupos]),
                    &mut mwview(a.get_data_mut(), ai(dpos - nb, j1) as i32, ldc, (lm).max(1)),
                    ldc,
                    &mut work.as_mat_mut(),
                );
                vpos = base + j1 + voff;
                taupos = base + j1 + toff;
                vt[vpos] = one;
                for i in 1..lm {
                    vt[vpos + i] = conj(a.get_data()[ai(dpos - nb - i, j1 + i)]);
                    a.get_data_mut()[ai(dpos - nb - i, j1 + i)] = zero;
                }
                let mut ctmp = conj(a.get_data()[ai(dpos - nb, j1)]);
                let mut vw = vwin(vt, vpos + 1, lm - 1);
                let mut tw = vt[taupos];
                larfg(lm, &mut ctmp, &mut vw, 1, &mut tw);
                if lm > 1 {
                    if lm > 1 {
                        put(vt, vpos + 1, &vw);
                    }
                }
                vt[taupos] = tw;
                a.get_data_mut()[ai(dpos - nb, j1)] = ctmp;
                larfx(
                    Side::Right,
                    ln - 1,
                    lm,
                    &rview(vt.get_data(), vpos - 1),
                    vt[taupos],
                    &mut mwview(
                        a.get_data_mut(),
                        ai(dpos - nb + 1, j1) as i32,
                        ldc,
                        (lm).max(1),
                    ),
                    ldc,
                    &mut work.as_mat_mut(),
                );
            }
        }
    } else {
        if ttype == 1 {
            let lm = ed - st + 1;
            vt[vpos] = one;
            for i in 1..lm {
                vt[vpos + i] = a.get_data()[ai(ofdpos + i, st - 1)];
                a.get_data_mut()[ai(ofdpos + i, st - 1)] = zero;
            }
            let mut alpha = a.get_data()[ai(ofdpos, st - 1)];
            let mut vw = vwin(vt, vpos + 1, lm - 1);
            let mut tw = vt[taupos];
            larfg(lm, &mut alpha, &mut vw, 1, &mut tw);
            if lm > 1 {
                if lm > 1 {
                    put(vt, vpos + 1, &vw);
                }
            }
            vt[taupos] = tw;
            a.get_data_mut()[ai(ofdpos, st - 1)] = alpha;
            apply_larfy(a, vt, work, vpos, taupos, lm);
        }
        if ttype == 3 {
            let lm = ed - st + 1;
            apply_larfy(a, vt, work, vpos, taupos, lm);
        }
        if ttype == 2 {
            let j1 = ed + 1;
            let j2 = (ed + nb).min(n);
            let ln = ed - st + 1;
            let lm = j2 - j1 + 1;
            if lm > 0 {
                larfx(
                    Side::Right,
                    lm,
                    ln,
                    &rview(vt.get_data(), vpos - 1),
                    vt[taupos],
                    &mut mwview(a.get_data_mut(), ai(dpos + nb, st) as i32, ldc, (ln).max(1)),
                    ldc,
                    &mut work.as_mat_mut(),
                );
                vpos = base + j1 + voff;
                taupos = base + j1 + toff;
                vt[vpos] = one;
                for i in 1..lm {
                    vt[vpos + i] = a.get_data()[ai(dpos + nb + i, st)];
                    a.get_data_mut()[ai(dpos + nb + i, st)] = zero;
                }
                let mut alpha = a.get_data()[ai(dpos + nb, st)];
                let mut vw = vwin(vt, vpos + 1, lm - 1);
                let mut tw = vt[taupos];
                larfg(lm, &mut alpha, &mut vw, 1, &mut tw);
                if lm > 1 {
                    if lm > 1 {
                        put(vt, vpos + 1, &vw);
                    }
                }
                vt[taupos] = tw;
                a.get_data_mut()[ai(dpos + nb, st)] = alpha;
                larfx(
                    Side::Left,
                    lm,
                    ln - 1,
                    &rview(vt.get_data(), vpos - 1),
                    conj(vt[taupos]),
                    &mut mwview(
                        a.get_data_mut(),
                        ai(dpos + nb - 1, st + 1) as i32,
                        ldc,
                        (ln - 1).max(1),
                    ),
                    ldc,
                    &mut work.as_mat_mut(),
                );
            }
        }
    }
}
