//! Two-stage tridiagonalization, stage two: `sytrd_sb2st`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces the band matrix `ab` (output of the first stage) to real symmetric
//! tridiagonal form `d`, `e`. Only `vect = NoVectors` is supported, as in the
//! reference. The sweeps run sequentially (the reference's OpenMP task
//! version computes the same values).
//!
//! # Arguments
//! See the reference documentation. `lhous` and `lwork` are the lengths of
//! `hous` and `work`; `*_work_size` gives the minimal `(lhous, lwork)`.
//!
//! # Errors
//! Validates `vect` (2), `n` (4), `kd` (5), `ldab` (7), `lhous` (11) and
//! `lwork` (13).

#![allow(
    clippy::if_not_else,
    clippy::range_plus_one,
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::float_cmp
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::ilaenv2stage::ilaenv2stage;
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larfx::{clarfx_m, dlarfx_m, slarfx_m, zlarfx_m};
use crate::larfy::{clarfy_m, dlarfy_m, slarfy_m, zlarfy_m};
use crate::options::{EigJob, Side, Uplo};
use crate::roundup_lwork::sroundup_lwork;
use crate::sb2st_kernels::sb2st_kernels;

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: RealScalar> {
    name: &'static str,
    complex: bool,
    roundup: fn(i32) -> R,
    larfg: fn(i32, &mut T, &mut Fa<T>, i32, &mut T),
    larfx: fn(Side, i32, i32, &MatRef<'_, T>, T, &mut MatMut<'_, T>, i32, &mut MatMut<'_, T>),
    larfy: fn(Uplo, i32, &MatRef<'_, T>, i32, T, &mut MatMut<'_, T>, i32, &mut MatMut<'_, T>),
    conj: fn(T) -> T,
    /// `(ABS(TMP), TMP / ABS(TMP) or ONE)` for the complex `KD = 1` case.
    phase: fn(T) -> (R, T),
}

fn single_roundup(x: i32) -> f32 {
    sroundup_lwork(x)
}
fn double_roundup(x: i32) -> f64 {
    f64::from(x)
}
fn real_phase_f32(t: f32) -> (f32, f32) {
    (t, t)
}
fn real_phase_f64(t: f64) -> (f64, f64) {
    (t, t)
}
fn cphase32(t: Complex<f32>) -> (f32, Complex<f32>) {
    let a = t.norm();
    if a != 0.0 {
        (a, Complex::new(t.re / a, t.im / a))
    } else {
        (a, Complex::new(1.0, 0.0))
    }
}
fn cphase64(t: Complex<f64>) -> (f64, Complex<f64>) {
    let a = t.norm();
    if a != 0.0 {
        (a, Complex::new(t.re / a, t.im / a))
    } else {
        (a, Complex::new(1.0, 0.0))
    }
}

macro_rules! sb2st_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $complex:expr, $roundup:ident,
     $larfg:ident, $larfx:ident, $larfy:ident, $conj:expr, $phase:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            stage1: bool,
            vect: EigJob,
            uplo: Uplo,
            n: i32,
            kd: i32,
            ab: &mut FortranArray<$t>,
            ldab: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            hous: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let kit = Kit::<$t, $r> {
                name: $nm,
                complex: $complex,
                roundup: $roundup,
                larfg: $larfg,
                larfx: $larfx,
                larfy: $larfy,
                conj: $conj,
                phase: $phase,
            };
            sb2st(stage1, vect, uplo, n, kd, ab, ldab, d, e, hous, work, &kit)
        }

        /// The minimal `(lhous, lwork)`.
        #[must_use]
        pub fn $size(vect: EigJob, n: i32, kd: i32) -> (i32, i32) {
            sizes(vect, n, kd, $nm).1
        }
    };
}

sb2st_wrapper!(
    /// Real Single Precision implementation of `sytrd_sb2st`
    ssytrd_sb2st,
    ssytrd_sb2st_work_size,
    f32,
    f32,
    "SSYTRD_SB2ST",
    false,
    single_roundup,
    slarfg,
    slarfx_m,
    slarfy_m,
    |x: f32| x,
    real_phase_f32
);
sb2st_wrapper!(
    /// Real Double Precision implementation of `sytrd_sb2st`
    dsytrd_sb2st,
    dsytrd_sb2st_work_size,
    f64,
    f64,
    "DSYTRD_SB2ST",
    false,
    double_roundup,
    dlarfg,
    dlarfx_m,
    dlarfy_m,
    |x: f64| x,
    real_phase_f64
);
sb2st_wrapper!(
    /// Complex Single Precision implementation of `hetrd_hb2st`
    chetrd_hb2st,
    chetrd_hb2st_work_size,
    Complex<f32>,
    f32,
    "CHETRD_HB2ST",
    true,
    single_roundup,
    clarfg,
    clarfx_m,
    clarfy_m,
    |x: Complex<f32>| x.conj(),
    cphase32
);
sb2st_wrapper!(
    /// Complex Double Precision implementation of `hetrd_hb2st`
    zhetrd_hb2st,
    zhetrd_hb2st_work_size,
    Complex<f64>,
    f64,
    "ZHETRD_HB2ST",
    true,
    double_roundup,
    zlarfg,
    zlarfx_m,
    zlarfy_m,
    |x: Complex<f64>| x.conj(),
    cphase64
);

/// `(ib, (lhmin, lwmin))`.
fn sizes(vect: EigJob, n: i32, kd: i32, name: &str) -> (i32, (i32, i32)) {
    let v = if vect == EigJob::Vectors { "V" } else { "N" };
    let ib = ilaenv2stage(2, name, v, n, kd, -1, -1);
    if n == 0 || kd <= 1 {
        (ib, (1, 1))
    } else {
        (
            ib,
            (
                ilaenv2stage(3, name, v, n, kd, ib, -1),
                ilaenv2stage(4, name, v, n, kd, ib, -1),
            ),
        )
    }
}

fn sb2st<T, R>(
    _stage1: bool,
    vect: EigJob,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    hous: &mut Fa<T>,
    work: &mut Fa<T>,
    kit: &Kit<T, R>,
) -> Result<()>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let upper = uplo == Uplo::Upper;
    let lhous = hous.get_data().len() as i32;
    let lwork = work.get_data().len() as i32;
    let (ib, (lhmin, lwmin)) = sizes(vect, n, kd, kit.name);
    if vect != EigJob::NoVectors {
        return Err(LapackError::invalid_argument(2, "VECT must be 'N'"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(5, "KD must be non-negative"));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            7,
            "LDAB must be at least KD+1",
        ));
    } else if lhous < lhmin {
        return Err(LapackError::invalid_argument(11, "LHOUS is too small"));
    } else if lwork < lwmin {
        return Err(LapackError::invalid_argument(13, "LWORK is too small"));
    }
    let (zero, one) = (T::zero(), T::one());
    let rzero = R::zero();
    let ru = kit.roundup;
    let as_t = |x: R| T::from_real(x);
    hous.get_data_mut()[0] = as_t(ru(lhmin));
    work.get_data_mut()[0] = as_t(ru(lwmin));
    if n == 0 {
        hous.get_data_mut()[0] = one;
        work.get_data_mut()[0] = one;
        return Ok(());
    }
    let ldv = kd + ib;
    let _ = ldv;
    let sizetau = 2 * n;
    let indtau = 1;
    let indv = indtau + sizetau;
    let lda = 2 * kd + 1;
    let sizea = lda * n;
    let inda = 1;
    let indw = inda + sizea;
    let _ = indw;
    let (apos, awpos, dpos, ofdpos, abdpos, abofdpos);
    if upper {
        apos = inda + kd;
        awpos = inda;
        dpos = apos + kd;
        ofdpos = dpos - 1;
        abdpos = kd + 1;
        abofdpos = kd;
    } else {
        apos = inda;
        awpos = inda + kd + 1;
        dpos = apos;
        ofdpos = dpos + 1;
        abdpos = 1;
        abofdpos = 2;
    }
    let abi = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldab as usize;
    let wi = |k: i32| (k - 1) as usize;
    if kd == 0 {
        for i in 1..=n {
            d[i] = ab.get_data()[abi(abdpos, i)].real_part();
        }
        for i in 1..n {
            e[i] = rzero;
        }
        hous.get_data_mut()[0] = one;
        work.get_data_mut()[0] = one;
        return Ok(());
    }
    if kd == 1 {
        for i in 1..=n {
            d[i] = ab.get_data()[abi(abdpos, i)].real_part();
        }
        if upper {
            for i in 1..n {
                if kit.complex {
                    let (abstmp, tmp) = (kit.phase)(ab.get_data()[abi(abofdpos, i + 1)]);
                    ab.get_data_mut()[abi(abofdpos, i + 1)] = as_t(abstmp);
                    e[i] = abstmp;
                    if i < n - 1 {
                        let p = abi(abofdpos, i + 2);
                        ab.get_data_mut()[p] = ab.get_data()[p] * tmp;
                    }
                } else {
                    e[i] = ab.get_data()[abi(abofdpos, i + 1)].real_part();
                }
            }
        } else {
            for i in 1..n {
                if kit.complex {
                    let (abstmp, tmp) = (kit.phase)(ab.get_data()[abi(abofdpos, i)]);
                    ab.get_data_mut()[abi(abofdpos, i)] = as_t(abstmp);
                    e[i] = abstmp;
                    if i < n - 1 {
                        let p = abi(abofdpos, i + 1);
                        ab.get_data_mut()[p] = ab.get_data()[p] * tmp;
                    }
                } else {
                    e[i] = ab.get_data()[abi(abofdpos, i)].real_part();
                }
            }
        }
        hous.get_data_mut()[0] = one;
        work.get_data_mut()[0] = one;
        return Ok(());
    }

    let thgrsiz = n;
    let grsiz = 1;
    let shift = 3;
    let stepercol = (shift + grsiz - 1) / grsiz;
    let thgrnb = (n - 1 + thgrsiz - 1) / thgrsiz;
    // DLACPY("A", KD+1, N, AB, LDAB, WORK(APOS), LDA)
    for j in 0..n {
        for i in 0..=kd {
            let src = ab.get_data()[(i + j * ldab) as usize];
            work.get_data_mut()[wi(apos) + (i + j * lda) as usize] = src;
        }
    }
    // DLASET("A", KD, N, ZERO, ZERO, WORK(AWPOS), LDA)
    for j in 0..n {
        for i in 0..kd {
            work.get_data_mut()[wi(awpos) + (i + j * lda) as usize] = zero;
        }
    }
    let mut kwork = FortranArray::new(
        &vec![zero; (n + 2 * kd + 2) as usize],
        &[(n + 2 * kd + 2) as usize],
    );
    for thgrid in 1..=thgrnb {
        let mut stt = (thgrid - 1) * thgrsiz + 1;
        let thed = (stt + thgrsiz - 1).min(n - 1);
        for i in stt..n {
            let ed = i.min(thed);
            if stt > ed {
                break;
            }
            for m in 1..=stepercol {
                let st = stt;
                for sweepid in st..=ed {
                    for k in 1..=grsiz {
                        let myid = (i - sweepid) * (stepercol * grsiz) + (m - 1) * grsiz + k;
                        let ttype = if myid == 1 { 1 } else { myid % 2 + 2 };
                        let (stind, edind, blklastind);
                        if ttype == 2 {
                            let colpt = (myid / 2) * kd + sweepid;
                            stind = colpt - kd + 1;
                            edind = colpt.min(n);
                            blklastind = colpt;
                        } else {
                            let colpt = ((myid + 1) / 2) * kd + sweepid;
                            stind = colpt - kd + 1;
                            edind = colpt.min(n);
                            blklastind = if stind >= edind - 1 && edind == n {
                                n
                            } else {
                                0
                            };
                        }
                        sb2st_kernels(
                            uplo,
                            false,
                            ttype,
                            stind,
                            edind,
                            sweepid,
                            n,
                            kd,
                            ib,
                            work,
                            lda,
                            hous,
                            indv - 1,
                            indtau - 1,
                            ldv,
                            &mut kwork,
                            kit.larfg,
                            kit.larfx,
                            kit.larfy,
                            kit.conj,
                        );
                        if blklastind >= n - 1 {
                            stt += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    for i in 1..=n {
        d[i] = work.get_data()[wi(dpos) + ((i - 1) * lda) as usize].real_part();
    }
    if upper {
        for i in 1..n {
            e[i] = work.get_data()[wi(ofdpos) + (i * lda) as usize].real_part();
        }
    } else {
        for i in 1..n {
            e[i] = work.get_data()[wi(ofdpos) + ((i - 1) * lda) as usize].real_part();
        }
    }
    work.get_data_mut()[0] = as_t(ru(lwmin));
    Ok(())
}
