//! Reduces a symmetric (Hermitian) band matrix to tridiagonal form: `sbtrd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces a real symmetric (complex Hermitian, `hbtrd`) band matrix `A` to
//! real symmetric tridiagonal form `T` by an orthogonal (unitary) similarity
//! transformation, `Qᴴ·A·Q = T`, with plane rotations chased along the band.
//!
//! # Arguments
//! - `vect`: [`BandVect::NoQ`] for no `Q`, [`BandVect::Form`] to form it from
//!   the identity, [`BandVect::Update`] to update the `q` supplied.
//! - `uplo`, `n`, `kd`, `ab`, `ldab`: The band triangle; overwritten.
//! - `d`, `e`: `[out]` the diagonal and off-diagonal of `T`.
//! - `q`, `ldq`: The matrix `Q` (referenced unless `vect` is `NoQ`).
//! - `work`: `n` entries of scratch.
//!
//! # Errors
//! Validates `n` (3), `kd` (4), `ldab` (6) and `ldq` (10).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::range_plus_one,
    clippy::assign_op_pattern,
    clippy::useless_let_if_seq,
    clippy::needless_late_init,
    clippy::if_same_then_else,
    clippy::range_minus_one,
    clippy::type_complexity,
    clippy::if_not_else,
    clippy::semicolon_if_nothing_returned,
    clippy::float_cmp
)]

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::blas::rot::{crot, drot, srot, zrot};
use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::largv::{
    clar2v, clargv, clartv, dlar2v, dlargv, dlartv, slar2v, slargv, slartv, zlar2v, zlargv, zlartv,
};
use crate::lartg::{clartg, dlartg, slartg, zlartg};
use crate::options::{BandVect, Uplo};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: Number> {
    lartg: fn(T, T, &mut R, &mut T, &mut T),
    largv: fn(i32, &mut Fa<T>, i32, &mut Fa<T>, i32, &mut Fa<R>, i32),
    lartv: fn(i32, &mut Fa<T>, i32, &mut Fa<T>, i32, &Fa<R>, &Fa<T>, i32),
    lar2v: fn(i32, &mut Fa<T>, &mut Fa<T>, &mut Fa<T>, i32, &Fa<R>, &Fa<T>, i32),
    rot: fn(i32, &mut Fa<T>, i32, &mut Fa<T>, i32, R, T),
    scal: fn(i32, T, &mut Fa<T>, i32),
    herm: bool,
}

macro_rules! sbtrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr, $lartg:ident, $largv:ident,
     $lartv:ident, $lar2v:ident, $rot:ident, $scal:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            vect: BandVect, uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32,
            d: &mut FortranArray<$r>, e: &mut FortranArray<$r>, q: &mut FortranArray<$t>,
            ldq: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let kit = Kit::<$t, $r> {
                lartg: $lartg,
                largv: $largv,
                lartv: $lartv,
                lar2v: $lar2v,
                rot: $rot,
                scal: $scal,
                herm: $herm,
            };
            sbtrd(&kit, vect, uplo, n, kd, ab, ldab, d, e, q, ldq, work)
        }
    };
}

sbtrd_wrapper!(
    /// Real Single Precision implementation of `sbtrd`
    ssbtrd, f32, f32, false, slartg, slargv, slartv, slar2v, srot, sscal
);
sbtrd_wrapper!(
    /// Real Double Precision implementation of `sbtrd`
    dsbtrd, f64, f64, false, dlartg, dlargv, dlartv, dlar2v, drot, dscal
);
sbtrd_wrapper!(
    /// Complex Single Precision implementation of `hbtrd`
    chbtrd, Complex<f32>, f32, true, clartg, clargv, clartv, clar2v, crot, cscal
);
sbtrd_wrapper!(
    /// Complex Double Precision implementation of `hbtrd`
    zhbtrd, Complex<f64>, f64, true, zlartg, zlargv, zlartv, zlar2v, zrot, zscal
);

fn sbtrd<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    vect: BandVect,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    q: &mut Fa<T>,
    ldq: i32,
    work: &mut Fa<T>,
) -> Result<()> {
    let initq = vect == BandVect::Form;
    let wantq = vect != BandVect::NoQ;
    let upper = uplo == Uplo::Upper;
    let kd1 = kd + 1;
    let kdm1 = kd - 1;
    let incx = ldab - 1;
    let mut iqend = 1i32;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(4, "KD must be non-negative"));
    } else if ldab < kd1 {
        return Err(LapackError::invalid_argument(
            6,
            "LDAB must be at least KD + 1",
        ));
    } else if ldq < 1.max(n) && wantq {
        return Err(LapackError::invalid_argument(
            10,
            "LDQ must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let (zero_r, one_r) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let (ldu, ldqu) = (ldab as usize, ldq as usize);
    let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldu;
    let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldqu;
    if initq {
        let qd = q.get_data_mut();
        for j in 1..=n {
            for i in 1..=n {
                qd[iq(i, j)] = if i == j { cone } else { czero };
            }
        }
    }
    let inca = kd1 * ldab;
    let kdn = (n - 1).min(kd);
    let abd = ab.get_data_mut();
    let dd = d.get_data_mut();
    let wd = work.get_data_mut();
    let qd = q.get_data_mut();
    let re = |x: T| T::from_real(x.real_part());
    // 1-based index into d / work
    let x = |j: i32| (j - 1) as usize;
    // Strided windows over `ab`.
    let gv = |data: &[T], off: usize, inc: i32, cnt: i32| {
        vget(data, off, inc as usize, cnt.max(0) as usize)
    };
    let pv = |data: &mut [T], off: usize, inc: i32, cnt: i32, v: &Fa<T>| {
        vput(data, off, inc as usize, cnt.max(0) as usize, v)
    };
    let gr = |data: &[R], off: usize, inc: i32, cnt: i32| {
        vget(data, off, inc as usize, cnt.max(0) as usize)
    };
    let pr = |data: &mut [R], off: usize, inc: i32, cnt: i32, v: &Fa<R>| {
        vput(data, off, inc as usize, cnt.max(0) as usize, v)
    };

    // ROT(cnt, a-window(off1,inc1), b-window(off2,inc2), c, s) on a slice
    let rot_ab = |abd: &mut [T], cnt: i32, o1: usize, i1: i32, o2: usize, i2: i32, c: R, s: T| {
        if cnt <= 0 {
            return;
        }
        let mut xa = gv(abd, o1, i1, cnt);
        let mut ya = gv(abd, o2, i2, cnt);
        (kit.rot)(cnt, &mut xa, 1, &mut ya, 1, c, s);
        pv(abd, o1, i1, cnt, &xa);
        pv(abd, o2, i2, cnt, &ya);
    };
    let rot_q = |qd: &mut [T], cnt: i32, o1: usize, o2: usize, c: R, s: T| {
        let mut xa = gv(qd, o1, 1, cnt);
        let mut ya = gv(qd, o2, 1, cnt);
        (kit.rot)(cnt, &mut xa, 1, &mut ya, 1, c, s);
        pv(qd, o1, 1, cnt, &xa);
        pv(qd, o2, 1, cnt, &ya);
    };
    // LARGV(nr, ab(ox), inca, work(j1), kd1, d(j1), kd1)
    let call_largv = |abd: &mut [T], wd: &mut [T], dd: &mut [R], nr: i32, ox: usize, j1: i32| {
        let mut xa = gv(abd, ox, inca, nr);
        let mut ya = gv(wd, x(j1), kd1, nr);
        let mut ca = gr(dd, x(j1), kd1, nr);
        (kit.largv)(nr, &mut xa, 1, &mut ya, 1, &mut ca, 1);
        pv(abd, ox, inca, nr, &xa);
        pv(wd, x(j1), kd1, nr, &ya);
        pr(dd, x(j1), kd1, nr, &ca);
    };
    // LARTV(nr, ab(ox), inca, ab(oy), inca, d(j1), work(j1), kd1)
    let call_lartv = |abd: &mut [T], wd: &[T], dd: &[R], nr: i32, ox: usize, oy: usize, j1: i32| {
        let mut xa = gv(abd, ox, inca, nr);
        let mut ya = gv(abd, oy, inca, nr);
        let ca = gr(dd, x(j1), kd1, nr);
        let sa = gv(wd, x(j1), kd1, nr);
        (kit.lartv)(nr, &mut xa, 1, &mut ya, 1, &ca, &sa, 1);
        pv(abd, ox, inca, nr, &xa);
        pv(abd, oy, inca, nr, &ya);
    };
    // LAR2V(nr, ab(ox), ab(oy), ab(oz), inca, d(j1), work(j1), kd1)
    let call_lar2v =
        |abd: &mut [T], wd: &[T], dd: &[R], nr: i32, ox: usize, oy: usize, oz: usize, j1: i32| {
            let mut xa = gv(abd, ox, inca, nr);
            let mut ya = gv(abd, oy, inca, nr);
            let mut za = gv(abd, oz, inca, nr);
            let ca = gr(dd, x(j1), kd1, nr);
            let sa = gv(wd, x(j1), kd1, nr);
            (kit.lar2v)(nr, &mut xa, &mut ya, &mut za, 1, &ca, &sa, 1);
            pv(abd, ox, inca, nr, &xa);
            pv(abd, oy, inca, nr, &ya);
            pv(abd, oz, inca, nr, &za);
        };
    let conj_work = |wd: &mut [T], nr: i32, j1: i32| {
        if kit.herm {
            for k in 0..nr as usize {
                let p = x(j1) + k * kd1 as usize;
                wd[p] = wd[p].conjugate();
            }
        }
    };
    let sj = |wd: &[T], j: i32| wd[x(j)];
    let qrot_s = |s: T, up: bool| if kit.herm && up { s.conjugate() } else { s };

    if kd > 1 {
        let mut nr = 0i32;
        let mut j1 = kdn + 2;
        let mut j2 = 1i32;
        if kit.herm {
            let p = if upper { ia(kd1, 1) } else { ia(1, 1) };
            abd[p] = re(abd[p]);
        }
        for i in 1..=n - 2 {
            for k in (2..=kdn + 1).rev() {
                j1 += kdn;
                j2 += kdn;
                if upper {
                    if nr > 0 {
                        call_largv(abd, wd, dd, nr, ia(1, j1 - 1), j1);
                        if nr >= 2 * kd - 1 {
                            for l in 1..=kd - 1 {
                                call_lartv(abd, wd, dd, nr, ia(l + 1, j1 - 1), ia(l, j1), j1);
                            }
                        } else {
                            let jend = j1 + (nr - 1) * kd1;
                            let mut jinc = j1;
                            while jinc <= jend {
                                rot_ab(
                                    abd,
                                    kdm1,
                                    ia(2, jinc - 1),
                                    1,
                                    ia(1, jinc),
                                    1,
                                    dd[x(jinc)],
                                    sj(wd, jinc),
                                );
                                jinc += kd1;
                            }
                        }
                    }
                    if k > 2 {
                        if k <= n - i + 1 {
                            let (mut c, mut s, mut r) = (zero_r, czero, czero);
                            (kit.lartg)(
                                abd[ia(kd - k + 3, i + k - 2)],
                                abd[ia(kd - k + 2, i + k - 1)],
                                &mut c,
                                &mut s,
                                &mut r,
                            );
                            dd[x(i + k - 1)] = c;
                            wd[x(i + k - 1)] = s;
                            abd[ia(kd - k + 3, i + k - 2)] = r;
                            rot_ab(
                                abd,
                                k - 3,
                                ia(kd - k + 4, i + k - 2),
                                1,
                                ia(kd - k + 3, i + k - 1),
                                1,
                                dd[x(i + k - 1)],
                                sj(wd, i + k - 1),
                            );
                        }
                        nr += 1;
                        j1 = j1 - kdn - 1;
                    }
                    if nr > 0 {
                        call_lar2v(
                            abd,
                            wd,
                            dd,
                            nr,
                            ia(kd1, j1 - 1),
                            ia(kd1, j1),
                            ia(kd, j1),
                            j1,
                        );
                    }
                    if nr > 0 {
                        conj_work(wd, nr, j1);
                        if 2 * kd - 1 < nr {
                            for l in 1..=kd - 1 {
                                let nrt = if j2 + l > n { nr - 1 } else { nr };
                                if nrt > 0 {
                                    call_lartv(
                                        abd,
                                        wd,
                                        dd,
                                        nrt,
                                        ia(kd - l, j1 + l),
                                        ia(kd - l + 1, j1 + l),
                                        j1,
                                    );
                                }
                            }
                        } else {
                            let j1end = j1 + kd1 * (nr - 2);
                            if j1end >= j1 {
                                let mut jin = j1;
                                while jin <= j1end {
                                    rot_ab(
                                        abd,
                                        kd - 1,
                                        ia(kd - 1, jin + 1),
                                        incx,
                                        ia(kd, jin + 1),
                                        incx,
                                        dd[x(jin)],
                                        sj(wd, jin),
                                    );
                                    jin += kd1;
                                }
                            }
                            let lend = kdm1.min(n - j2);
                            let last = j1end + kd1;
                            if lend > 0 {
                                rot_ab(
                                    abd,
                                    lend,
                                    ia(kd - 1, last + 1),
                                    incx,
                                    ia(kd, last + 1),
                                    incx,
                                    dd[x(last)],
                                    sj(wd, last),
                                );
                            }
                        }
                    }
                } else {
                    if nr > 0 {
                        call_largv(abd, wd, dd, nr, ia(kd1, j1 - kd1), j1);
                        if nr > 2 * kd - 1 {
                            for l in 1..=kd - 1 {
                                call_lartv(
                                    abd,
                                    wd,
                                    dd,
                                    nr,
                                    ia(kd1 - l, j1 - kd1 + l),
                                    ia(kd1 - l + 1, j1 - kd1 + l),
                                    j1,
                                );
                            }
                        } else {
                            let jend = j1 + kd1 * (nr - 1);
                            let mut jinc = j1;
                            while jinc <= jend {
                                rot_ab(
                                    abd,
                                    kdm1,
                                    ia(kd, jinc - kd),
                                    incx,
                                    ia(kd1, jinc - kd),
                                    incx,
                                    dd[x(jinc)],
                                    sj(wd, jinc),
                                );
                                jinc += kd1;
                            }
                        }
                    }
                    if k > 2 {
                        if k <= n - i + 1 {
                            let (mut c, mut s, mut r) = (zero_r, czero, czero);
                            (kit.lartg)(abd[ia(k - 1, i)], abd[ia(k, i)], &mut c, &mut s, &mut r);
                            dd[x(i + k - 1)] = c;
                            wd[x(i + k - 1)] = s;
                            abd[ia(k - 1, i)] = r;
                            rot_ab(
                                abd,
                                k - 3,
                                ia(k - 2, i + 1),
                                ldab - 1,
                                ia(k - 1, i + 1),
                                ldab - 1,
                                dd[x(i + k - 1)],
                                sj(wd, i + k - 1),
                            );
                        }
                        nr += 1;
                        j1 = j1 - kdn - 1;
                    }
                    if nr > 0 {
                        call_lar2v(abd, wd, dd, nr, ia(1, j1 - 1), ia(1, j1), ia(2, j1 - 1), j1);
                    }
                    if nr > 0 {
                        conj_work(wd, nr, j1);
                        if nr > 2 * kd - 1 {
                            for l in 1..=kd - 1 {
                                let nrt = if j2 + l > n { nr - 1 } else { nr };
                                if nrt > 0 {
                                    call_lartv(
                                        abd,
                                        wd,
                                        dd,
                                        nrt,
                                        ia(l + 2, j1 - 1),
                                        ia(l + 1, j1),
                                        j1,
                                    );
                                }
                            }
                        } else {
                            let j1end = j1 + kd1 * (nr - 2);
                            if j1end >= j1 {
                                let mut j1inc = j1;
                                while j1inc <= j1end {
                                    rot_ab(
                                        abd,
                                        kdm1,
                                        ia(3, j1inc - 1),
                                        1,
                                        ia(2, j1inc),
                                        1,
                                        dd[x(j1inc)],
                                        sj(wd, j1inc),
                                    );
                                    j1inc += kd1;
                                }
                            }
                            let lend = kdm1.min(n - j2);
                            let last = j1end + kd1;
                            if lend > 0 {
                                rot_ab(
                                    abd,
                                    lend,
                                    ia(3, last - 1),
                                    1,
                                    ia(2, last),
                                    1,
                                    dd[x(last)],
                                    sj(wd, last),
                                );
                            }
                        }
                    }
                }
                if wantq {
                    if initq {
                        iqend = iqend.max(j2);
                        let mut i2 = 0.max(k - 3);
                        let mut iqaend = 1 + i * kd;
                        if k == 2 {
                            iqaend += kd;
                        }
                        iqaend = iqaend.min(iqend);
                        let mut j = j1;
                        while j <= j2 {
                            let ibl = i - i2 / kdm1;
                            i2 += 1;
                            let iqb = 1.max(j - ibl);
                            let nq = 1 + iqaend - iqb;
                            iqaend = (iqaend + kd).min(iqend);
                            rot_q(
                                qd,
                                nq,
                                iq(iqb, j - 1),
                                iq(iqb, j),
                                dd[x(j)],
                                qrot_s(sj(wd, j), upper),
                            );
                            j += kd1;
                        }
                    } else {
                        let mut j = j1;
                        while j <= j2 {
                            rot_q(
                                qd,
                                n,
                                iq(1, j - 1),
                                iq(1, j),
                                dd[x(j)],
                                qrot_s(sj(wd, j), upper),
                            );
                            j += kd1;
                        }
                    }
                }
                if j2 + kdn > n {
                    nr -= 1;
                    j2 = j2 - kdn - 1;
                }
                let mut j = j1;
                while j <= j2 {
                    if upper {
                        wd[x(j + kd)] = wd[x(j)] * abd[ia(1, j + kd)];
                        abd[ia(1, j + kd)] = T::from_real(dd[x(j)]) * abd[ia(1, j + kd)];
                    } else {
                        wd[x(j + kd)] = wd[x(j)] * abd[ia(kd1, j)];
                        abd[ia(kd1, j)] = T::from_real(dd[x(j)]) * abd[ia(kd1, j)];
                    }
                    j += kd1;
                }
            }
        }
    }
    // E and D
    let e_d = e.get_data_mut();
    if kd > 0 {
        for i in 1..=n - 1 {
            let p = if upper { ia(kd, i + 1) } else { ia(2, i) };
            if kit.herm {
                let t0 = abd[p];
                let abst = t0.modulus();
                abd[p] = T::from_real(abst);
                e_d[x(i)] = abst;
                let t = if abst == zero_r {
                    cone
                } else {
                    t0.fortran_div(T::from_real(abst))
                };
                if i < n - 1 {
                    let p2 = if upper { ia(kd, i + 2) } else { ia(2, i + 1) };
                    abd[p2] = abd[p2] * t;
                }
                if wantq {
                    let mut col = gv(qd, iq(1, i + 1), 1, n);
                    let alpha = if upper { t.conjugate() } else { t };
                    (kit.scal)(n, alpha, &mut col, 1);
                    pv(qd, iq(1, i + 1), 1, n, &col);
                }
            } else {
                e_d[x(i)] = abd[p].real_part();
            }
        }
    } else {
        for i in 1..=n - 1 {
            e_d[x(i)] = zero_r;
        }
    }
    let dfin = d.get_data_mut();
    for i in 1..=n {
        dfin[x(i)] = abd[if upper { ia(kd1, i) } else { ia(1, i) }].real_part();
    }
    let _ = one_r;
    Ok(())
}
