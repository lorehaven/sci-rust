//! Reorders a generalized Schur form around selected eigenvalues (`tgsen`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgsen` reorders the generalized (real / complex) Schur decomposition of
//! `(A, B)` so that a selected cluster of eigenvalues appears in the leading
//! diagonal blocks, with `Q` and `Z` updated, using [`crate::tgexc`]. It can
//! also compute the reciprocal condition numbers `pl`, `pr` of the left and
//! right deflating subspaces and the Dif estimates.
//!
//! # Arguments
//! - `ijob`: `0` only reorder; `1` also `pl`/`pr`; `2`/`3` Dif (Frobenius /
//!   1-norm estimate); `4`/`5` both.
//! - `wantq`, `wantz`, `select`, `n`, `a`, `b`, `q`, `z` and their leading
//!   dimensions.
//! - `alphar`, `alphai`, `beta` (real) or `alpha`, `beta` (complex): The
//!   reordered eigenvalues.
//! - `pl`, `pr`, `dif`: Condition number outputs (`dif` has two entries).
//! - `work`, `iwork`: Workspace; `work(1)` / `iwork(1)` return the minimal
//!   sizes. The minimum depends on the number `m` of selected eigenvalues.
//!
//! # Errors
//! Validates `ijob` (1), `select` (4), `n` (5), `lda` (7), `ldb` (9), `ldq`,
//! `ldz`, `work` and `iwork`.
//!
//! # Returns
//! `(m, info)`: the dimension of the selected subspace and `0` or `1` if the
//! reordering failed (ill-conditioned swap).

#![allow(
    clippy::useless_let_if_seq,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::items_after_statements,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::cognitive_complexity,
    clippy::collapsible_if,
    clippy::needless_late_init,
    clippy::range_plus_one,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::assign_op_pattern,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::ptr_arg,
    clippy::unnecessary_cast
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::block;
use crate::helpers::jacobi::Ops;
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lag2::lag2;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Trans;
use crate::tgexc::{ctgexc, dtgexc, stgexc, ztgexc};
use crate::tgsyl::{ctgsyl, dtgsyl, stgsyl, ztgsyl};

const IDIFJB: i32 = 3;

type Tgsyl<T, R> = fn(
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut R,
    &mut R,
    &mut FortranArray<T>,
    &mut FortranArray<i32>,
) -> Result<i32>;

/// Locations of the four coefficient windows of one `tgsyl` call: `(row, col)`
/// (1-based) in `A` / `B` of the two square blocks.
struct Sylv {
    trans: Trans,
    ijb: i32,
    mm: i32,
    nn: i32,
    n1: i32,
    n2: i32,
    a1: (usize, usize),
    a2: (usize, usize),
    b1: (usize, usize),
    b2: (usize, usize),
}

/// One `tgsyl` call on windows of `A`, `B` and of the shared `work` array
/// (`C` at `work(1)`, `F` at `work(n1*n2+1)`, scratch from `work(2*n1*n2+1)`),
/// writing the results back.
#[allow(clippy::too_many_arguments)]
fn sylv<T, R>(
    tgsyl: Tgsyl<T, R>,
    ad: &[T],
    lda: usize,
    bd: &[T],
    ldb: usize,
    w: &mut [T],
    iwork: &mut FortranArray<i32>,
    sv: &Sylv,
    dscale: &mut R,
    dif: &mut R,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (mm, nn) = (sv.mm as usize, sv.nn as usize);
    let n12 = (sv.n1 * sv.n2) as usize;
    // Flat-memory window: the reference's complex "C" branch passes `B` and `B(I,I)` in swapped
    // order, so a window can extend past the array; entries beyond it read as zero.
    let win = |d: &[T], ld: usize, pos: (usize, usize), sz: usize| {
        let off = (pos.0 - 1) + (pos.1 - 1) * ld;
        let mut v = Vec::with_capacity(sz * sz);
        for c in 0..sz {
            for r in 0..sz {
                v.push(d.get(off + r + c * ld).copied().unwrap_or_else(T::zero));
            }
        }
        if v.is_empty() {
            return block(d, 0, ld.max(1), 0, 0);
        }
        FortranArray::new(&v, &[sz, sz])
    };
    let a_ = win(ad, lda, sv.a1, mm);
    let b_ = win(ad, lda, sv.a2, nn);
    let d_ = win(bd, ldb, sv.b1, mm);
    let e_ = win(bd, ldb, sv.b2, nn);
    let mut c2 = block(&w[..n12], 0, mm, mm, nn);
    let mut f_ = block(&w[n12..2 * n12], 0, mm, mm, nn);
    let rest = w.len() - 2 * n12;
    let mut wk = FortranArray::new(&w[2 * n12..], &[rest.max(1)]);
    let info = tgsyl(
        sv.trans,
        sv.ijb,
        sv.mm,
        sv.nn,
        &a_,
        sv.mm.max(1),
        &b_,
        sv.nn.max(1),
        &mut c2,
        sv.mm.max(1),
        &d_,
        sv.mm.max(1),
        &e_,
        sv.nn.max(1),
        &mut f_,
        sv.mm.max(1),
        dscale,
        dif,
        &mut wk,
        iwork,
    )?;
    w[..n12].copy_from_slice(&c2.get_data()[..n12]);
    w[n12..2 * n12].copy_from_slice(&f_.get_data()[..n12]);
    let copy = rest.min(wk.get_data().len());
    w[2 * n12..2 * n12 + copy].copy_from_slice(&wk.get_data()[..copy]);
    Ok(info)
}

type TgexcR<R> = fn(
    bool,
    bool,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut i32,
    &mut i32,
    &mut FortranArray<R>,
) -> Result<i32>;
type Lacn2R<R> = fn(
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<i32>,
    &mut R,
    &mut i32,
    &mut [i32; 3],
);
type LassqR<R> = fn(i32, &FortranArray<R>, i32, &mut R, &mut R);

macro_rules! tgsen_real_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $tgexc:ident, $tgsyl:ident, $lacn2:ident, $lassq:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            ijob: i32, wantq: bool, wantz: bool, select: &[bool], n: i32, a: &mut FortranArray<$r>, lda: i32,
            b: &mut FortranArray<$r>, ldb: i32, alphar: &mut FortranArray<$r>, alphai: &mut FortranArray<$r>,
            beta: &mut FortranArray<$r>, q: &mut FortranArray<$r>, ldq: i32, z: &mut FortranArray<$r>, ldz: i32,
            pl: &mut $r, pr: &mut $r, dif: &mut FortranArray<$r>, work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<(i32, i32)> {
            let eps = $lam(MachineParam::Precision);
            let smlnum = $lam(MachineParam::SafeMin) / eps;
            tgsen_real::<$r>(
                ijob, wantq, wantz, select, n, a, lda, b, ldb, alphar, alphai, beta, q, ldq, z, ldz, pl, pr, dif, work,
                iwork, eps, smlnum, $tgexc, $tgsyl, $lacn2, $lassq,
            )
        }
    };
}

tgsen_real_wrapper!(
    /// Real Single Precision implementation of tgsen
    stgsen,
    f32,
    slamch,
    stgexc,
    stgsyl,
    slacn2,
    slassq
);
tgsen_real_wrapper!(
    /// Real Double Precision implementation of tgsen
    dtgsen,
    f64,
    dlamch,
    dtgexc,
    dtgsyl,
    dlacn2,
    dlassq
);

#[allow(clippy::too_many_arguments)]
fn tgsen_real<R: RealScalar + Ops>(
    ijob: i32,
    wantq: bool,
    wantz: bool,
    select: &[bool],
    n: i32,
    a: &mut FortranArray<R>,
    lda: i32,
    b: &mut FortranArray<R>,
    ldb: i32,
    alphar: &mut FortranArray<R>,
    alphai: &mut FortranArray<R>,
    beta: &mut FortranArray<R>,
    q: &mut FortranArray<R>,
    ldq: i32,
    z: &mut FortranArray<R>,
    ldz: i32,
    pl: &mut R,
    pr: &mut R,
    dif: &mut FortranArray<R>,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    eps: R,
    smlnum: R,
    tgexc: TgexcR<R>,
    tgsyl: Tgsyl<R, R>,
    lacn2: Lacn2R<R>,
    lassq: LassqR<R>,
) -> Result<(i32, i32)> {
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if !(0..=5).contains(&ijob) {
        return bad(1, "IJOB must be in 0..=5");
    } else if n < 0 {
        return bad(5, "N must be non-negative");
    } else if lda < 1.max(n) {
        return bad(7, "LDA must be at least max(1, N)");
    } else if ldb < 1.max(n) {
        return bad(9, "LDB must be at least max(1, N)");
    } else if ldq < 1 || (wantq && ldq < n) {
        return bad(14, "LDQ is too small");
    } else if ldz < 1 || (wantz && ldz < n) {
        return bad(16, "LDZ is too small");
    } else if (select.len() as i32) < n {
        return bad(4, "SELECT is too short");
    }
    let (zero, one) = (R::zero(), R::one());
    let wantp = ijob == 1 || ijob >= 4;
    let wantd1 = ijob == 2 || ijob == 4;
    let wantd2 = ijob == 3 || ijob == 5;
    let wantd = wantd1 || wantd2;
    let (nu, lda_u, ldb_u, ldq_u) = (n as usize, lda as usize, ldb as usize, ldq as usize);
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
    // count of selected eigenvalues
    let mut m = 0i32;
    {
        let ad = a.get_data();
        let mut pair = false;
        for k in 1..=nu {
            if pair {
                pair = false;
            } else if k < nu {
                if ad[ia(k + 1, k)] == zero {
                    if select[k - 1] {
                        m += 1;
                    }
                } else {
                    pair = true;
                    if select[k - 1] || select[k] {
                        m += 2;
                    }
                }
            } else if select[nu - 1] {
                m += 1;
            }
        }
    }
    let (lwmin, liwmin) = if ijob == 1 || ijob == 2 || ijob == 4 {
        (1.max(4 * n + 16).max(2 * m * (n - m) + 1), 1.max(n + 6))
    } else if ijob == 3 || ijob == 5 {
        (
            1.max(4 * n + 16).max(4 * m * (n - m)),
            1.max(2 * m * (n - m)).max(n + 6),
        )
    } else {
        (1.max(4 * n + 16), 1)
    };
    let lwork = work.get_data().len() as i32;
    work.get_data_mut()[0] = R::from(lwmin).unwrap();
    iwork.get_data_mut()[0] = liwmin;
    if lwork < lwmin {
        return bad(22, "WORK is too short");
    } else if (iwork.get_data().len() as i32) < liwmin {
        return bad(24, "IWORK is too short");
    }
    let mut info = 0;
    let mut dscale = zero;
    let mut dsum = one;
    'main: {
        if m == n || m == 0 {
            if wantp {
                *pl = one;
                *pr = one;
            }
            if wantd {
                dscale = zero;
                dsum = one;
                for i in 1..=nu {
                    let ca = FortranArray::new(&a.get_data()[ia(1, i)..ia(1, i) + nu], &[nu]);
                    lassq(n, &ca, 1, &mut dscale, &mut dsum);
                    let cb = FortranArray::new(&b.get_data()[ib(1, i)..ib(1, i) + nu], &[nu]);
                    lassq(n, &cb, 1, &mut dscale, &mut dsum);
                }
                dif.get_data_mut()[0] = dscale * dsum.sqrt();
                dif.get_data_mut()[1] = dif.get_data()[0];
            }
            break 'main;
        }
        let mut ks = 0i32;
        let mut pair = false;
        for k in 1..=n {
            if pair {
                pair = false;
                continue;
            }
            let mut swap = select[(k - 1) as usize];
            if k < n && a.get_data()[ia(k as usize + 1, k as usize)] != zero {
                pair = true;
                swap = swap || select[k as usize];
            }
            if swap {
                ks += 1;
                let mut kk = k;
                let mut ierr = 0;
                if k != ks {
                    ierr = tgexc(
                        wantq, wantz, n, a, lda, b, ldb, q, ldq, z, ldz, &mut kk, &mut ks, work,
                    )?;
                }
                if ierr > 0 {
                    info = 1;
                    if wantp {
                        *pl = zero;
                        *pr = zero;
                    }
                    if wantd {
                        dif.get_data_mut()[0] = zero;
                        dif.get_data_mut()[1] = zero;
                    }
                    break 'main;
                }
                if pair {
                    ks += 1;
                }
            }
        }
        let (n1, n2) = (m, n - m);
        let i = (n1 + 1) as usize;
        let n12 = (n1 * n2) as usize;
        if wantp {
            {
                let (ad, bd) = (a.get_data(), b.get_data());
                let w = work.get_data_mut();
                for c in 0..n2 as usize {
                    for r in 0..n1 as usize {
                        w[r + c * n1 as usize] = ad[ia(1 + r, i + c)];
                        w[n12 + r + c * n1 as usize] = bd[ib(1 + r, i + c)];
                    }
                }
            }
            let sv = Sylv {
                trans: Trans::NoTranspose,
                ijb: 0,
                mm: n1,
                nn: n2,
                n1,
                n2,
                a1: (1, 1),
                a2: (i, i),
                b1: (1, 1),
                b2: (i, i),
            };
            let _ierr = sylv(
                tgsyl,
                a.get_data(),
                lda_u,
                b.get_data(),
                ldb_u,
                work.get_data_mut(),
                iwork,
                &sv,
                &mut dscale,
                &mut dif.get_data_mut()[0],
            )?;
            let w = work.get_data();
            for (which, off) in [(0usize, 0usize), (1, n12)] {
                let mut rdscal = zero;
                let mut dsum2 = one;
                let xv = FortranArray::new(&w[off..off + n12.max(1)], &[n12.max(1)]);
                lassq(n1 * n2, &xv, 1, &mut rdscal, &mut dsum2);
                let mut p = rdscal * dsum2.sqrt();
                if p == zero {
                    p = one;
                } else {
                    p = dscale / ((dscale * dscale / p + p).sqrt() * p.sqrt());
                }
                if which == 0 {
                    *pl = p;
                } else {
                    *pr = p;
                }
            }
        }
        if wantd {
            if wantd1 {
                let ijb = IDIFJB;
                let sv1 = Sylv {
                    trans: Trans::NoTranspose,
                    ijb,
                    mm: n1,
                    nn: n2,
                    n1,
                    n2,
                    a1: (1, 1),
                    a2: (i, i),
                    b1: (1, 1),
                    b2: (i, i),
                };
                sylv(
                    tgsyl,
                    a.get_data(),
                    lda_u,
                    b.get_data(),
                    ldb_u,
                    work.get_data_mut(),
                    iwork,
                    &sv1,
                    &mut dscale,
                    &mut dif.get_data_mut()[0],
                )?;
                let sv2 = Sylv {
                    trans: Trans::NoTranspose,
                    ijb,
                    mm: n2,
                    nn: n1,
                    n1,
                    n2,
                    a1: (i, i),
                    a2: (1, 1),
                    b1: (i, i),
                    b2: (1, 1),
                };
                sylv(
                    tgsyl,
                    a.get_data(),
                    lda_u,
                    b.get_data(),
                    ldb_u,
                    work.get_data_mut(),
                    iwork,
                    &sv2,
                    &mut dscale,
                    &mut dif.get_data_mut()[1],
                )?;
            } else {
                let mut kase = 0i32;
                let mn2 = 2 * n1 * n2;
                let mut isave = [0i32; 3];
                let mut est_idx = 0usize;
                for pass in 0..2 {
                    est_idx = pass;
                    loop {
                        {
                            let w = work.get_data_mut();
                            let mnu = mn2 as usize;
                            let mut x = FortranArray::new(&w[..mnu.max(1)], &[mnu.max(1)]);
                            let mut v = FortranArray::new(&w[mnu..2 * mnu.max(1)], &[mnu.max(1)]);
                            lacn2(
                                mn2,
                                &mut v,
                                &mut x,
                                iwork,
                                &mut dif.get_data_mut()[est_idx],
                                &mut kase,
                                &mut isave,
                            );
                            w[..mnu].copy_from_slice(&x.get_data()[..mnu]);
                            w[mnu..2 * mnu].copy_from_slice(&v.get_data()[..mnu]);
                        }
                        if kase == 0 {
                            break;
                        }
                        let tr = if kase == 1 {
                            Trans::NoTranspose
                        } else {
                            Trans::Transpose
                        };
                        let sv = if pass == 0 {
                            Sylv {
                                trans: tr,
                                ijb: 0,
                                mm: n1,
                                nn: n2,
                                n1,
                                n2,
                                a1: (1, 1),
                                a2: (i, i),
                                b1: (1, 1),
                                b2: (i, i),
                            }
                        } else {
                            Sylv {
                                trans: tr,
                                ijb: 0,
                                mm: n2,
                                nn: n1,
                                n1,
                                n2,
                                a1: (i, i),
                                a2: (1, 1),
                                b1: (i, i),
                                b2: (1, 1),
                            }
                        };
                        sylv(
                            tgsyl,
                            a.get_data(),
                            lda_u,
                            b.get_data(),
                            ldb_u,
                            work.get_data_mut(),
                            iwork,
                            &sv,
                            &mut dscale,
                            &mut dif.get_data_mut()[est_idx],
                        )?;
                    }
                    dif.get_data_mut()[est_idx] = dscale / dif.get_data()[est_idx];
                }
                let _ = est_idx;
            }
        }
    }
    // eigenvalues (and sign normalisation of B's diagonal for 1-by-1 blocks)
    let mut pair = false;
    for k in 1..=nu {
        if pair {
            pair = false;
            continue;
        }
        if k < nu && a.get_data()[ia(k + 1, k)] != zero {
            pair = true;
        }
        if pair {
            let (ad, bd) = (a.get_data(), b.get_data());
            let ab = FortranArray::new(
                &[
                    ad[ia(k, k)],
                    ad[ia(k + 1, k)],
                    ad[ia(k, k + 1)],
                    ad[ia(k + 1, k + 1)],
                ],
                &[2, 2],
            );
            let bb = FortranArray::new(
                &[
                    bd[ib(k, k)],
                    bd[ib(k + 1, k)],
                    bd[ib(k, k + 1)],
                    bd[ib(k + 1, k + 1)],
                ],
                &[2, 2],
            );
            let w = work.get_data_mut();
            w[0] = ad[ia(k, k)];
            w[1] = ad[ia(k + 1, k)];
            w[2] = ad[ia(k, k + 1)];
            w[3] = ad[ia(k + 1, k + 1)];
            w[4] = bd[ib(k, k)];
            w[5] = bd[ib(k + 1, k)];
            w[6] = bd[ib(k, k + 1)];
            w[7] = bd[ib(k + 1, k + 1)];
            let (s1, s2, wr1, wr2, wi) = lag2(&ab, 2, &bb, 2, smlnum * eps);
            beta.get_data_mut()[k - 1] = s1;
            beta.get_data_mut()[k] = s2;
            alphar.get_data_mut()[k - 1] = wr1;
            alphar.get_data_mut()[k] = wr2;
            alphai.get_data_mut()[k - 1] = wi;
            alphai.get_data_mut()[k] = -wi;
        } else {
            if one.copysign(b.get_data()[ib(k, k)]) < zero {
                for i in 1..=nu {
                    let (aki, bki) = (ia(k, i), ib(k, i));
                    a.get_data_mut()[aki] = -a.get_data()[aki];
                    b.get_data_mut()[bki] = -b.get_data()[bki];
                    if wantq {
                        let qik = (i - 1) + (k - 1) * ldq_u;
                        q.get_data_mut()[qik] = -q.get_data()[qik];
                    }
                }
            }
            alphar.get_data_mut()[k - 1] = a.get_data()[ia(k, k)];
            alphai.get_data_mut()[k - 1] = zero;
            beta.get_data_mut()[k - 1] = b.get_data()[ib(k, k)];
        }
    }
    work.get_data_mut()[0] = R::from(lwmin).unwrap();
    iwork.get_data_mut()[0] = liwmin;
    Ok((m, info))
}

type TgexcC<R> = fn(
    bool,
    bool,
    i32,
    &mut FortranArray<Complex<R>>,
    i32,
    &mut FortranArray<Complex<R>>,
    i32,
    &mut FortranArray<Complex<R>>,
    i32,
    &mut FortranArray<Complex<R>>,
    i32,
    i32,
    &mut i32,
) -> Result<i32>;
type Lacn2C<R> = fn(
    i32,
    &mut FortranArray<Complex<R>>,
    &mut FortranArray<Complex<R>>,
    &mut R,
    &mut i32,
    &mut [i32; 3],
);
type LassqC<R> = fn(i32, &FortranArray<Complex<R>>, i32, &mut R, &mut R);

macro_rules! tgsen_cplx_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $tgexc:ident, $tgsyl:ident, $lacn2:ident, $lassq:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            ijob: i32, wantq: bool, wantz: bool, select: &[bool], n: i32, a: &mut FortranArray<Complex<$r>>, lda: i32,
            b: &mut FortranArray<Complex<$r>>, ldb: i32, alpha: &mut FortranArray<Complex<$r>>,
            beta: &mut FortranArray<Complex<$r>>, q: &mut FortranArray<Complex<$r>>, ldq: i32,
            z: &mut FortranArray<Complex<$r>>, ldz: i32, pl: &mut $r, pr: &mut $r, dif: &mut FortranArray<$r>,
            work: &mut FortranArray<Complex<$r>>, iwork: &mut FortranArray<i32>,
        ) -> Result<(i32, i32)> {
            let safmin = $lam(MachineParam::SafeMin);
            tgsen_cplx::<$r>(
                ijob, wantq, wantz, select, n, a, lda, b, ldb, alpha, beta, q, ldq, z, ldz, pl, pr, dif, work, iwork,
                safmin, $tgexc, $tgsyl, $lacn2, $lassq,
            )
        }
    };
}

tgsen_cplx_wrapper!(
    /// Complex Single Precision implementation of tgsen
    ctgsen,
    f32,
    slamch,
    ctgexc,
    ctgsyl,
    clacn2,
    classq
);
tgsen_cplx_wrapper!(
    /// Complex Double Precision implementation of tgsen
    ztgsen,
    f64,
    dlamch,
    ztgexc,
    ztgsyl,
    zlacn2,
    zlassq
);

#[allow(clippy::too_many_arguments)]
fn tgsen_cplx<R: RealScalar>(
    ijob: i32,
    wantq: bool,
    wantz: bool,
    select: &[bool],
    n: i32,
    a: &mut FortranArray<Complex<R>>,
    lda: i32,
    b: &mut FortranArray<Complex<R>>,
    ldb: i32,
    alpha: &mut FortranArray<Complex<R>>,
    beta: &mut FortranArray<Complex<R>>,
    q: &mut FortranArray<Complex<R>>,
    ldq: i32,
    z: &mut FortranArray<Complex<R>>,
    ldz: i32,
    pl: &mut R,
    pr: &mut R,
    dif: &mut FortranArray<R>,
    work: &mut FortranArray<Complex<R>>,
    iwork: &mut FortranArray<i32>,
    safmin: R,
    tgexc: TgexcC<R>,
    tgsyl: Tgsyl<Complex<R>, R>,
    lacn2: Lacn2C<R>,
    lassq: LassqC<R>,
) -> Result<(i32, i32)>
where
    Complex<R>: Scalar<Real = R> + Number,
{
    type C<R> = Complex<R>;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if !(0..=5).contains(&ijob) {
        return bad(1, "IJOB must be in 0..=5");
    } else if n < 0 {
        return bad(5, "N must be non-negative");
    } else if lda < 1.max(n) {
        return bad(7, "LDA must be at least max(1, N)");
    } else if ldb < 1.max(n) {
        return bad(9, "LDB must be at least max(1, N)");
    } else if ldq < 1 || (wantq && ldq < n) {
        return bad(13, "LDQ is too small");
    } else if ldz < 1 || (wantz && ldz < n) {
        return bad(15, "LDZ is too small");
    } else if (select.len() as i32) < n {
        return bad(4, "SELECT is too short");
    }
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (C::<R>::new(zero, zero), C::<R>::new(one, zero));
    let wantp = ijob == 1 || ijob >= 4;
    let wantd1 = ijob == 2 || ijob == 4;
    let wantd2 = ijob == 3 || ijob == 5;
    let wantd = wantd1 || wantd2;
    let (nu, lda_u, ldb_u, ldq_u) = (n as usize, lda as usize, ldb as usize, ldq as usize);
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
    let m = select.iter().take(nu).filter(|&&s| s).count() as i32;
    for k in 1..=nu {
        alpha.get_data_mut()[k - 1] = a.get_data()[ia(k, k)];
        beta.get_data_mut()[k - 1] = b.get_data()[ib(k, k)];
    }
    let (lwmin, liwmin) = if ijob == 1 || ijob == 2 || ijob == 4 {
        (1.max(2 * m * (n - m) + 1), 1.max(n + 2))
    } else if ijob == 3 || ijob == 5 {
        (1.max(4 * m * (n - m)), 1.max(2 * m * (n - m)).max(n + 2))
    } else {
        (1, 1)
    };
    let lwork = work.get_data().len() as i32;
    work.get_data_mut()[0] = C::<R>::from_real(R::from(lwmin).unwrap());
    iwork.get_data_mut()[0] = liwmin;
    if lwork < lwmin {
        return bad(21, "WORK is too short");
    } else if (iwork.get_data().len() as i32) < liwmin {
        return bad(23, "IWORK is too short");
    }
    let mut info = 0;
    let mut dscale = zero;
    let mut dsum = one;
    'main: {
        if m == n || m == 0 {
            if wantp {
                *pl = one;
                *pr = one;
            }
            if wantd {
                dscale = zero;
                dsum = one;
                for i in 1..=nu {
                    let ca = FortranArray::new(&a.get_data()[ia(1, i)..ia(1, i) + nu], &[nu]);
                    lassq(n, &ca, 1, &mut dscale, &mut dsum);
                    let cb = FortranArray::new(&b.get_data()[ib(1, i)..ib(1, i) + nu], &[nu]);
                    lassq(n, &cb, 1, &mut dscale, &mut dsum);
                }
                dif.get_data_mut()[0] = dscale * dsum.sqrt();
                dif.get_data_mut()[1] = dif.get_data()[0];
            }
            break 'main;
        }
        let mut ks = 0i32;
        for k in 1..=n {
            if select[(k - 1) as usize] {
                ks += 1;
                let mut ierr = 0;
                if k != ks {
                    ierr = tgexc(wantq, wantz, n, a, lda, b, ldb, q, ldq, z, ldz, k, &mut ks)?;
                }
                if ierr > 0 {
                    info = 1;
                    if wantp {
                        *pl = zero;
                        *pr = zero;
                    }
                    if wantd {
                        dif.get_data_mut()[0] = zero;
                        dif.get_data_mut()[1] = zero;
                    }
                    break 'main;
                }
            }
        }
        let (n1, n2) = (m, n - m);
        let i = (n1 + 1) as usize;
        let n12 = (n1 * n2) as usize;
        if wantp {
            {
                let (ad, bd) = (a.get_data(), b.get_data());
                let w = work.get_data_mut();
                for c in 0..n2 as usize {
                    for r in 0..n1 as usize {
                        w[r + c * n1 as usize] = ad[ia(1 + r, i + c)];
                        w[n12 + r + c * n1 as usize] = bd[ib(1 + r, i + c)];
                    }
                }
            }
            let sv = Sylv {
                trans: Trans::NoTranspose,
                ijb: 0,
                mm: n1,
                nn: n2,
                n1,
                n2,
                a1: (1, 1),
                a2: (i, i),
                b1: (1, 1),
                b2: (i, i),
            };
            let _ierr = sylv(
                tgsyl,
                a.get_data(),
                lda_u,
                b.get_data(),
                ldb_u,
                work.get_data_mut(),
                iwork,
                &sv,
                &mut dscale,
                &mut dif.get_data_mut()[0],
            )?;
            let w = work.get_data();
            for (which, off) in [(0usize, 0usize), (1, n12)] {
                let mut rdscal = zero;
                let mut dsum2 = one;
                let xv = FortranArray::new(&w[off..off + n12.max(1)], &[n12.max(1)]);
                lassq(n1 * n2, &xv, 1, &mut rdscal, &mut dsum2);
                let mut p = rdscal * dsum2.sqrt();
                if p == zero {
                    p = one;
                } else {
                    p = dscale / ((dscale * dscale / p + p).sqrt() * p.sqrt());
                }
                if which == 0 {
                    *pl = p;
                } else {
                    *pr = p;
                }
            }
        }
        if wantd {
            if wantd1 {
                let ijb = IDIFJB;
                let sv1 = Sylv {
                    trans: Trans::NoTranspose,
                    ijb,
                    mm: n1,
                    nn: n2,
                    n1,
                    n2,
                    a1: (1, 1),
                    a2: (i, i),
                    b1: (1, 1),
                    b2: (i, i),
                };
                sylv(
                    tgsyl,
                    a.get_data(),
                    lda_u,
                    b.get_data(),
                    ldb_u,
                    work.get_data_mut(),
                    iwork,
                    &sv1,
                    &mut dscale,
                    &mut dif.get_data_mut()[0],
                )?;
                let sv2 = Sylv {
                    trans: Trans::NoTranspose,
                    ijb,
                    mm: n2,
                    nn: n1,
                    n1,
                    n2,
                    a1: (i, i),
                    a2: (1, 1),
                    b1: (i, i),
                    b2: (1, 1),
                };
                sylv(
                    tgsyl,
                    a.get_data(),
                    lda_u,
                    b.get_data(),
                    ldb_u,
                    work.get_data_mut(),
                    iwork,
                    &sv2,
                    &mut dscale,
                    &mut dif.get_data_mut()[1],
                )?;
            } else {
                let mut kase = 0i32;
                let mn2 = 2 * n1 * n2;
                let mnu = mn2 as usize;
                let mut isave = [0i32; 3];
                for pass in 0..2usize {
                    loop {
                        {
                            let w = work.get_data_mut();
                            let mut x = FortranArray::new(&w[..mnu], &[mnu]);
                            let mut v = FortranArray::new(&w[mnu..2 * mnu], &[mnu]);
                            lacn2(
                                mn2,
                                &mut v,
                                &mut x,
                                &mut dif.get_data_mut()[pass],
                                &mut kase,
                                &mut isave,
                            );
                            w[..mnu].copy_from_slice(&x.get_data()[..mnu]);
                            w[mnu..2 * mnu].copy_from_slice(&v.get_data()[..mnu]);
                        }
                        if kase == 0 {
                            break;
                        }
                        let tr = if kase == 1 {
                            Trans::NoTranspose
                        } else {
                            Trans::ConjugateTranspose
                        };
                        let sv = if pass == 0 {
                            Sylv {
                                trans: tr,
                                ijb: 0,
                                mm: n1,
                                nn: n2,
                                n1,
                                n2,
                                a1: (1, 1),
                                a2: (i, i),
                                b1: (1, 1),
                                b2: (i, i),
                            }
                        } else if kase == 1 {
                            Sylv {
                                trans: tr,
                                ijb: 0,
                                mm: n2,
                                nn: n1,
                                n1,
                                n2,
                                a1: (i, i),
                                a2: (1, 1),
                                b1: (i, i),
                                b2: (1, 1),
                            }
                        } else {
                            // the reference passes B and B(I,I) in the opposite order here
                            Sylv {
                                trans: tr,
                                ijb: 0,
                                mm: n2,
                                nn: n1,
                                n1,
                                n2,
                                a1: (i, i),
                                a2: (1, 1),
                                b1: (1, 1),
                                b2: (i, i),
                            }
                        };
                        sylv(
                            tgsyl,
                            a.get_data(),
                            lda_u,
                            b.get_data(),
                            ldb_u,
                            work.get_data_mut(),
                            iwork,
                            &sv,
                            &mut dscale,
                            &mut dif.get_data_mut()[pass],
                        )?;
                    }
                    dif.get_data_mut()[pass] = dscale / dif.get_data()[pass];
                }
            }
        }
        // make B's diagonal real and non-negative
        for k in 1..=nu {
            let bkk = b.get_data()[ib(k, k)];
            let ds = bkk.modulus();
            if ds > safmin {
                let temp1 = C::<R>::new(bkk.re / ds, bkk.im / ds).conjugate();
                let temp2 = C::<R>::new(bkk.re / ds, bkk.im / ds);
                b.get_data_mut()[ib(k, k)] = C::<R>::from_real(ds);
                for j in k + 1..=nu {
                    let idx = ib(k, j);
                    b.get_data_mut()[idx] = temp1 * b.get_data()[idx];
                }
                for j in k..=nu {
                    let idx = ia(k, j);
                    a.get_data_mut()[idx] = temp1 * a.get_data()[idx];
                }
                if wantq {
                    for r in 0..nu {
                        let idx = r + (k - 1) * ldq_u;
                        q.get_data_mut()[idx] = temp2 * q.get_data()[idx];
                    }
                }
            } else {
                b.get_data_mut()[ib(k, k)] = czero;
            }
            alpha.get_data_mut()[k - 1] = a.get_data()[ia(k, k)];
            beta.get_data_mut()[k - 1] = b.get_data()[ib(k, k)];
        }
        dscale = zero;
    }
    let _ = (cone, dscale);
    work.get_data_mut()[0] = C::<R>::from_real(R::from(lwmin).unwrap());
    iwork.get_data_mut()[0] = liwmin;
    Ok((m, info))
}
