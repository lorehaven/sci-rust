//! Two-stage Aasen factorization: `sytrf_aa_2stage`, `hetrf_aa_2stage`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes `A = U**T·T·U` or `A = L·T·L**T` (`**H` for the Hermitian form)
//! with `T` a symmetric (Hermitian) band matrix of half-bandwidth `nb`,
//! itself factorized by `gbtrf`, by the blocked Aasen algorithm.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The matrix; overwritten by the factor.
//! - `tb`: `[out]` the band matrix `T` and its `gbtrf` factorization;
//!   `tb.len() >= 4n` (`sytrf_aa_2stage_work_size` gives the preferred size).
//! - `ipiv`, `ipiv2`: `[out]` the pivots of the panel factorizations and of
//!   `T`.
//! - `work`: At least `n` entries (`n * nb` for the preferred block size).
//!
//! # Errors
//! Validates `n` (2), `lda` (4), `tb` (6) and `work` (10).
//!
//! # Returns
//! `Ok(info)`: a positive `info` is an exactly singular `T`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::type_complexity
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::gbtrf::gbtrf;
use crate::getrf::getrf;
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::pttrf::PtElem;
use crate::sygst::sygst;

/// Which of the three reference variants is run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Real,
    CSym,
    Herm,
}

/// `C := alpha·op(A)·op(B) + beta·C` with `C` a window of `c`.
fn gm<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: &FortranArray<T>,
    b: &FortranArray<T>,
    beta: T,
    c: &mut [T],
    co: usize,
    ldc: usize,
) {
    let (ra, rb) = (
        if ta == Trans::NoTranspose { m } else { k },
        if tb == Trans::NoTranspose { k } else { n },
    );
    let mut cb = block(c, co, ldc, m, n);
    let _ = gemm(
        ta,
        tb,
        m as i32,
        n as i32,
        k as i32,
        alpha,
        a,
        ra.max(1) as i32,
        b,
        rb.max(1) as i32,
        beta,
        &mut cb,
        m.max(1) as i32,
    );
    put_block(c, co, ldc, m, n, &cb);
}

/// `B := op(A)^-1·B` / `B·op(A)^-1` with `B` a window of `b`.
pub(crate) fn tr<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    a: &FortranArray<T>,
    b: &mut [T],
    bo: usize,
    ldb: usize,
) {
    let na = if side == Side::Left { m } else { n };
    let mut bb = block(b, bo, ldb, m, n);
    let _ = trsm(
        side,
        uplo,
        trans,
        diag,
        m as i32,
        n as i32,
        T::one(),
        a,
        na.max(1) as i32,
        &mut bb,
        m.max(1) as i32,
    );
    put_block(b, bo, ldb, m, n, &bb);
}

pub(crate) fn sytrf_aa_2stage<T: PtElem + Jsv + core::ops::Neg<Output = T>>(
    kind: Kind,
    name: &str,
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    lda: usize,
    tb: &mut [T],
    ipiv: &mut [i32],
    ipiv2: &mut [i32],
    work: &mut [T],
) -> i32
where
    T::Real: Ops,
{
    if n == 0 {
        return 0;
    }
    let upper = uplo == Uplo::Upper;
    let herm = kind == Kind::Herm;
    let pre = &name[..1];
    let ltb = tb.len();
    let mut nb = ilaenv(1, name, if upper { "U" } else { "L" }, n as i32, -1, -1, -1) as usize;
    let ldtb = ltb / n;
    if ldtb < 3 * nb + 1 {
        nb = (ldtb - 1) / 3;
    }
    if work.len() < nb * n {
        nb = work.len() / n;
    }
    let nt = n.div_ceil(nb);
    let td = 2 * nb;
    let lt = ldtb - 1;
    let (zero, one) = (T::zero(), T::one());
    let neg1 = one.scale_real(-<T::Real as num_core::One>::one());
    let cj = |z: T| if herm { z.conjugate() } else { z };
    let tt = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let tc = if upper { Trans::NoTranspose } else { tt };
    let ga = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    // TB(p), p a 1-based position
    let tp = |p: i64| (p - 1) as usize;
    let (td_i, ldtb_i, nb_i) = (td as i64, ldtb as i64, nb as i64);
    let kb0 = nb.min(n);
    for j in 1..=kb0 {
        ipiv[j - 1] = j as i32;
    }
    tb[0] = T::from_real(<T::Real as num_core::NumCast>::from(nb).unwrap());
    let swp = |a: &mut [T], o1: usize, i1: usize, o2: usize, i2: usize, cnt: usize| {
        for t in 0..cnt {
            a.swap(o1 + t * i1, o2 + t * i2);
        }
    };
    let lacgv = |a: &mut [T], o: usize, inc: usize, cnt: usize| {
        if herm {
            for t in 0..cnt {
                a[o + t * inc] = a[o + t * inc].conjugate();
            }
        }
    };
    let mul = |j: usize| (j as i64) * nb_i;
    for j in 0..nt {
        let mut kb = nb.min(n - j * nb);
        // tb position helpers for this j
        let tjj = tp(td_i + 1 + mul(j) * ldtb_i); // TB(TD+1+(J*NB)*LDTB)
        for i in 1..j {
            let (jb, to, ao) = if i == 1 {
                (
                    if i == j - 1 { nb + kb } else { 2 * nb },
                    tp(td_i + 1 + mul(i) * ldtb_i),
                    if upper {
                        ga((i - 1) * nb + 1, j * nb + 1)
                    } else {
                        ga(j * nb + 1, (i - 1) * nb + 1)
                    },
                )
            } else {
                (
                    if i == j - 1 { 2 * nb + kb } else { 3 * nb },
                    tp(td_i + nb_i + 1 + mul(i - 1) * ldtb_i),
                    if upper {
                        ga((i - 2) * nb + 1, j * nb + 1)
                    } else {
                        ga(j * nb + 1, (i - 2) * nb + 1)
                    },
                )
            };
            let tbk = block(tb, to, lt, nb, jb);
            let (ab, tbb) = if upper {
                (block(a, ao, lda, jb, kb), Trans::NoTranspose)
            } else {
                (block(a, ao, lda, kb, jb), tc)
            };
            gm(
                Trans::NoTranspose,
                tbb,
                nb,
                kb,
                jb,
                one,
                &tbk,
                &ab,
                zero,
                work,
                i * nb,
                n,
            );
        }
        // T(J,J) from the diagonal block
        if upper {
            for c in 0..kb {
                for r in 0..=c {
                    tb[tjj + r + c * lt] = a[ga(j * nb + 1, j * nb + 1) + r + c * lda];
                }
            }
        } else {
            for c in 0..kb {
                for r in c..kb {
                    tb[tjj + r + c * lt] = a[ga(j * nb + 1, j * nb + 1) + r + c * lda];
                }
            }
        }
        if j > 1 {
            let wb = block(work, nb, n, (j - 1) * nb, kb);
            if upper {
                let ab = block(a, ga(1, j * nb + 1), lda, (j - 1) * nb, kb);
                gm(
                    tt,
                    Trans::NoTranspose,
                    kb,
                    kb,
                    (j - 1) * nb,
                    neg1,
                    &ab,
                    &wb,
                    one,
                    tb,
                    tjj,
                    lt,
                );
                let a1 = block(a, ga((j - 1) * nb + 1, j * nb + 1), lda, kb, kb);
                let t1 = block(tb, tp(td_i + nb_i + 1 + mul(j - 1) * ldtb_i), lt, kb, nb);
                gm(
                    tt,
                    Trans::NoTranspose,
                    kb,
                    nb,
                    kb,
                    one,
                    &a1,
                    &t1,
                    zero,
                    work,
                    0,
                    n,
                );
                let w1 = block(work, 0, n, kb, nb);
                let a2 = block(a, ga((j - 2) * nb + 1, j * nb + 1), lda, nb, kb);
                gm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    kb,
                    kb,
                    nb,
                    neg1,
                    &w1,
                    &a2,
                    one,
                    tb,
                    tjj,
                    lt,
                );
            } else {
                let ab = block(a, ga(j * nb + 1, 1), lda, kb, (j - 1) * nb);
                gm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    kb,
                    kb,
                    (j - 1) * nb,
                    neg1,
                    &ab,
                    &wb,
                    one,
                    tb,
                    tjj,
                    lt,
                );
                let a1 = block(a, ga(j * nb + 1, (j - 1) * nb + 1), lda, kb, kb);
                let t1 = block(tb, tp(td_i + nb_i + 1 + mul(j - 1) * ldtb_i), lt, kb, nb);
                gm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    kb,
                    nb,
                    kb,
                    one,
                    &a1,
                    &t1,
                    zero,
                    work,
                    0,
                    n,
                );
                let w1 = block(work, 0, n, kb, nb);
                let a2 = block(a, ga(j * nb + 1, (j - 2) * nb + 1), lda, kb, nb);
                gm(
                    Trans::NoTranspose,
                    tt,
                    kb,
                    kb,
                    nb,
                    neg1,
                    &w1,
                    &a2,
                    one,
                    tb,
                    tjj,
                    lt,
                );
            }
        }
        let expand = |tb: &mut [T]| {
            for i in 1..=kb {
                let diag = tp(td_i + 1 + (mul(j) + i as i64 - 1) * ldtb_i);
                if herm {
                    tb[diag] = T::from_real(tb[diag].real_part());
                }
                for k in i + 1..=kb {
                    let (lo, up) = (
                        tp(td_i + (k - i) as i64 + 1 + (mul(j) + i as i64 - 1) * ldtb_i),
                        tp(td_i - (k as i64 - (i as i64 + 1)) + (mul(j) + k as i64 - 1) * ldtb_i),
                    );
                    if upper {
                        tb[lo] = cj(tb[up]);
                    } else {
                        tb[up] = cj(tb[lo]);
                    }
                }
            }
        };
        let tri_a = |a: &[T]| {
            if upper {
                block(a, ga((j - 1) * nb + 1, j * nb + 1), lda, kb, kb)
            } else {
                block(a, ga(j * nb + 1, (j - 1) * nb + 1), lda, kb, kb)
            }
        };
        let ul = if upper { Uplo::Upper } else { Uplo::Lower };
        match kind {
            Kind::Real | Kind::Herm => {
                if j > 0 {
                    let bblk = tri_a(a);
                    let mut tt_ = block(tb, tjj, lt, kb, kb);
                    let _ = sygst(
                        1,
                        ul,
                        kb as i32,
                        &mut tt_,
                        kb.max(1) as i32,
                        &bblk,
                        kb.max(1) as i32,
                        herm,
                        &format!("{pre}{}", if herm { "HEGST" } else { "SYGST" }),
                    );
                    put_block(tb, tjj, lt, kb, kb, &tt_);
                }
                expand(tb);
            }
            Kind::CSym => {
                expand(tb);
                if j > 0 {
                    let ta_ = tri_a(a);
                    if upper {
                        tr(
                            Side::Left,
                            ul,
                            Trans::Transpose,
                            Diag::NonUnit,
                            kb,
                            kb,
                            &ta_,
                            tb,
                            tjj,
                            lt,
                        );
                        tr(
                            Side::Right,
                            ul,
                            Trans::NoTranspose,
                            Diag::NonUnit,
                            kb,
                            kb,
                            &ta_,
                            tb,
                            tjj,
                            lt,
                        );
                    } else {
                        tr(
                            Side::Left,
                            ul,
                            Trans::NoTranspose,
                            Diag::NonUnit,
                            kb,
                            kb,
                            &ta_,
                            tb,
                            tjj,
                            lt,
                        );
                        tr(
                            Side::Right,
                            ul,
                            Trans::Transpose,
                            Diag::NonUnit,
                            kb,
                            kb,
                            &ta_,
                            tb,
                            tjj,
                            lt,
                        );
                    }
                }
                if !upper {
                    expand(tb);
                }
            }
        }
        if j + 1 < nt {
            let ncol = n - (j + 1) * nb;
            if j > 0 {
                let (o, ldt, cols) = (
                    if j == 1 {
                        tjj
                    } else {
                        tp(td_i + nb_i + 1 + mul(j - 1) * ldtb_i)
                    },
                    lt,
                    if j == 1 { kb } else { nb + kb },
                );
                let t1 = block(tb, o, ldt, kb, cols);
                if upper {
                    let a1 = if j == 1 {
                        block(a, ga((j - 1) * nb + 1, j * nb + 1), lda, kb, kb)
                    } else {
                        block(a, ga((j - 2) * nb + 1, j * nb + 1), lda, cols, kb)
                    };
                    gm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        kb,
                        kb,
                        cols,
                        one,
                        &t1,
                        &a1,
                        zero,
                        work,
                        j * nb,
                        n,
                    );
                    let wb = block(work, nb, n, j * nb, nb);
                    let a2 = block(a, ga(1, (j + 1) * nb + 1), lda, j * nb, ncol);
                    gm(
                        tt,
                        Trans::NoTranspose,
                        nb,
                        ncol,
                        j * nb,
                        neg1,
                        &wb,
                        &a2,
                        one,
                        a,
                        ga(j * nb + 1, (j + 1) * nb + 1),
                        lda,
                    );
                } else {
                    let a1 = if j == 1 {
                        block(a, ga(j * nb + 1, (j - 1) * nb + 1), lda, kb, kb)
                    } else {
                        block(a, ga(j * nb + 1, (j - 2) * nb + 1), lda, kb, cols)
                    };
                    gm(
                        Trans::NoTranspose,
                        tt,
                        kb,
                        kb,
                        cols,
                        one,
                        &t1,
                        &a1,
                        zero,
                        work,
                        j * nb,
                        n,
                    );
                    let wb = block(work, nb, n, j * nb, nb);
                    let a2 = block(a, ga((j + 1) * nb + 1, 1), lda, ncol, j * nb);
                    gm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        ncol,
                        nb,
                        j * nb,
                        neg1,
                        &a2,
                        &wb,
                        one,
                        a,
                        ga((j + 1) * nb + 1, j * nb + 1),
                        lda,
                    );
                }
            }
            let ipo = (j + 1) * nb;
            let iinfo_ignored;
            if upper {
                for k in 1..=nb {
                    for t in 0..ncol {
                        work[(k - 1) * n + t] = a[ga(j * nb + k, (j + 1) * nb + 1) + t * lda];
                    }
                }
                let mut wb = block(work, 0, n, ncol, nb);
                iinfo_ignored = getrf(
                    ncol as i32,
                    nb as i32,
                    wb.get_data_mut(),
                    ncol.max(1) as i32,
                    &mut ipiv[ipo..],
                    &format!("{pre}GETRF"),
                );
                put_block(work, 0, n, ncol, nb, &wb);
                for k in 1..=nb {
                    if herm {
                        let cnt = (ncol as i64 - k as i64).max(0) as usize;
                        for t in 0..cnt {
                            a[ga(j * nb + k, (j + 1) * nb + k + 1) + t * lda] =
                                work[k + (k - 1) * n + t];
                        }
                        lacgv(work, (k - 1) * n, 1, k);
                    } else {
                        for t in 0..ncol {
                            a[ga(j * nb + k, (j + 1) * nb + 1) + t * lda] = work[(k - 1) * n + t];
                        }
                    }
                }
            } else {
                let mut ab = block(a, ga((j + 1) * nb + 1, j * nb + 1), lda, ncol, nb);
                iinfo_ignored = getrf(
                    ncol as i32,
                    nb as i32,
                    ab.get_data_mut(),
                    ncol.max(1) as i32,
                    &mut ipiv[ipo..],
                    &format!("{pre}GETRF"),
                );
                put_block(a, ga((j + 1) * nb + 1, j * nb + 1), lda, ncol, nb, &ab);
            }
            let _ = iinfo_ignored;
            kb = nb.min(n - (j + 1) * nb);
            let tj1 = tp(td_i + nb_i + 1 + mul(j) * ldtb_i); // TB(TD+NB+1+(J*NB)*LDTB)
            for c in 0..nb {
                for r in 0..kb {
                    tb[tj1 + r + c * lt] = zero;
                }
            }
            // T(J+1,J) = upper triangle of the new U factor
            for c in 0..nb {
                for r in 0..=c.min(kb.saturating_sub(1)) {
                    if r < kb {
                        tb[tj1 + r + c * lt] = if upper {
                            work[r + c * n]
                        } else {
                            a[ga((j + 1) * nb + 1, j * nb + 1) + r + c * lda]
                        };
                    }
                }
            }
            if j > 0 {
                if upper {
                    let ab = block(a, ga((j - 1) * nb + 1, j * nb + 1), lda, nb, nb);
                    tr(
                        Side::Right,
                        Uplo::Upper,
                        Trans::NoTranspose,
                        Diag::Unit,
                        kb,
                        nb,
                        &ab,
                        tb,
                        tj1,
                        lt,
                    );
                } else {
                    let ab = block(a, ga(j * nb + 1, (j - 1) * nb + 1), lda, nb, nb);
                    tr(
                        Side::Right,
                        Uplo::Lower,
                        tt,
                        Diag::Unit,
                        kb,
                        nb,
                        &ab,
                        tb,
                        tj1,
                        lt,
                    );
                }
            }
            for k in 1..=nb {
                for i in 1..=kb {
                    let dst = tp(td_i - nb_i + k as i64 - i as i64
                        + 1
                        + (mul(j) + nb_i + i as i64 - 1) * ldtb_i);
                    let src = tp(td_i + nb_i + i as i64 - k as i64
                        + 1
                        + (mul(j) + k as i64 - 1) * ldtb_i);
                    tb[dst] = cj(tb[src]);
                }
            }
            // identity block in the strictly lower/upper part
            let lo = if upper {
                ga(j * nb + 1, (j + 1) * nb + 1)
            } else {
                ga((j + 1) * nb + 1, j * nb + 1)
            };
            for c in 0..nb {
                for r in 0..kb {
                    if upper {
                        if r > c {
                            a[lo + r + c * lda] = zero;
                        } else if r == c {
                            a[lo + r + c * lda] = one;
                        }
                    } else if r < c {
                        a[lo + r + c * lda] = zero;
                    } else if r == c {
                        a[lo + r + c * lda] = one;
                    }
                }
            }
            for k in 1..=kb {
                ipiv[(j + 1) * nb + k - 1] += ((j + 1) * nb) as i32;
                let i1 = (j + 1) * nb + k;
                let i2 = ipiv[(j + 1) * nb + k - 1] as usize;
                if i1 == i2 {
                    continue;
                }
                if upper {
                    swp(
                        a,
                        ga((j + 1) * nb + 1, i1),
                        1,
                        ga((j + 1) * nb + 1, i2),
                        1,
                        k - 1,
                    );
                    if i2 > i1 + 1 {
                        swp(a, ga(i1, i1 + 1), lda, ga(i1 + 1, i2), 1, i2 - i1 - 1);
                        lacgv(a, ga(i1 + 1, i2), 1, i2 - i1 - 1);
                    }
                    lacgv(a, ga(i1, i1 + 1), lda, i2 - i1);
                    if i2 < n {
                        swp(a, ga(i1, i2 + 1), lda, ga(i2, i2 + 1), lda, n - i2);
                    }
                } else {
                    swp(
                        a,
                        ga(i1, (j + 1) * nb + 1),
                        lda,
                        ga(i2, (j + 1) * nb + 1),
                        lda,
                        k - 1,
                    );
                    if i2 > i1 + 1 {
                        swp(a, ga(i1 + 1, i1), 1, ga(i2, i1 + 1), lda, i2 - i1 - 1);
                        lacgv(a, ga(i2, i1 + 1), lda, i2 - i1 - 1);
                    }
                    lacgv(a, ga(i1 + 1, i1), 1, i2 - i1);
                    if i2 < n {
                        swp(a, ga(i2 + 1, i1), 1, ga(i2 + 1, i2), 1, n - i2);
                    }
                }
                a.swap(ga(i1, i1), ga(i2, i2));
                if j > 0 {
                    if upper {
                        swp(a, ga(1, i1), 1, ga(1, i2), 1, j * nb);
                    } else {
                        swp(a, ga(i1, 1), lda, ga(i2, 1), lda, j * nb);
                    }
                }
            }
        }
    }
    gbtrf(
        &format!("{pre}GBTRF"),
        n as i32,
        n as i32,
        nb as i32,
        nb as i32,
        tb,
        ldtb as i32,
        ipiv2,
    )
}

/// The `(tb, work)` lengths of the reference's workspace query.
#[must_use]
pub fn sytrf_aa_2stage_work_size(uplo: Uplo, n: i32, complex: bool) -> (usize, usize) {
    let nb = i64::from(ilaenv(
        1,
        "DSYTRF_AA_2STAGE",
        if uplo == Uplo::Upper { "U" } else { "L" },
        n,
        -1,
        -1,
        -1,
    ));
    let (t, w) = ((3 * nb + 1) * i64::from(n), i64::from(n) * nb);
    if complex {
        (t.max(0) as usize, w.max(0) as usize)
    } else {
        (t.max(1) as usize, w.max(1) as usize)
    }
}

macro_rules! sytrf_aa_2stage_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $kind:expr, $sname:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, tb: &mut FortranArray<$t>,
            ipiv: &mut FortranArray<i32>, ipiv2: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let real = $kind == Kind::Real;
            let (ltb, lwork) = (tb.get_data().len() as i64, work.get_data().len() as i64);
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            } else if ltb < i64::from(if real { 1.max(4 * n) } else { 4 * n }) {
                return Err(LapackError::invalid_argument(6, "LTB is too small"));
            } else if lwork < i64::from(if real { 1.max(n) } else { n }) {
                return Err(LapackError::invalid_argument(10, "LWORK is too small"));
            }
            Ok(sytrf_aa_2stage::<$t>(
                $kind, $sname, uplo, n as usize, a.get_data_mut(), lda as usize,
                tb.get_data_mut(), ipiv.get_data_mut(), ipiv2.get_data_mut(), work.get_data_mut(),
            ))
        }
    };
}

sytrf_aa_2stage_wrapper!(
    /// Real Single Precision implementation of `sytrf_aa_2stage`
    ssytrf_aa_2stage,
    f32,
    Kind::Real,
    "SSYTRF_AA_2STAGE"
);
sytrf_aa_2stage_wrapper!(
    /// Real Double Precision implementation of `sytrf_aa_2stage`
    dsytrf_aa_2stage,
    f64,
    Kind::Real,
    "DSYTRF_AA_2STAGE"
);
sytrf_aa_2stage_wrapper!(
    /// Complex Single Precision implementation of `sytrf_aa_2stage` (symmetric)
    csytrf_aa_2stage,
    Complex<f32>,
    Kind::CSym,
    "CSYTRF_AA_2STAGE"
);
sytrf_aa_2stage_wrapper!(
    /// Complex Double Precision implementation of `sytrf_aa_2stage` (symmetric)
    zsytrf_aa_2stage,
    Complex<f64>,
    Kind::CSym,
    "ZSYTRF_AA_2STAGE"
);
sytrf_aa_2stage_wrapper!(
    /// Complex Single Precision implementation of `hetrf_aa_2stage` (Hermitian)
    chetrf_aa_2stage,
    Complex<f32>,
    Kind::Herm,
    "CHETRF_AA_2STAGE"
);
sytrf_aa_2stage_wrapper!(
    /// Complex Double Precision implementation of `hetrf_aa_2stage` (Hermitian)
    zhetrf_aa_2stage,
    Complex<f64>,
    Kind::Herm,
    "ZHETRF_AA_2STAGE"
);
