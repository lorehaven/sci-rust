//! QR / LQ factorization with automatically chosen blocking (`geqr`, `gemqr`,
//! `gelq`, `gemlq`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geqr` / `gelq` pick the block sizes with `ilaenv` and factor with the
//! compact-WY (`geqrt`, `gelqt`) or tall-skinny / short-wide kernels;
//! `gemqr` / `gemlq` apply the resulting `Q`.
//!
//! # Arguments
//! - `t`: Holds the block sizes (`T(2)`, `T(3)`) and the reflector factors
//!   (from `T(6)`); its length plays the role of `TSIZE`.
//! - `work`: Scratch; its length plays the role of `LWORK`.
//!
//! # Errors
//! `geqr` / `gelq`: `m` (1), `n` (2), `lda` (4), `t` (6), `work` (8). The apply
//! routines follow the reference argument positions.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::fn_params_excessive_bools,
    clippy::option_if_let_else,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gelqt::{cgelqt, dgelqt, sgelqt, zgelqt};
use crate::gemlqt::{cgemlqt, dgemlqt, sgemlqt, zgemlqt};
use crate::gemqrt::{cgemqrt, dgemqrt, sgemqrt, zgemqrt};
use crate::geqrt::{cgeqrt, dgeqrt, sgeqrt, zgeqrt};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::laswlq::{clamswlq, claswlq, dlamswlq, dlaswlq, slamswlq, slaswlq, zlamswlq, zlaswlq};
use crate::latsqr::{clamtsqr, clatsqr, dlamtsqr, dlatsqr, slamtsqr, slatsqr, zlamtsqr, zlatsqr};
use crate::options::{Side, Trans};

/// Block sizes and workspace requirements chosen by `geqr` / `gelq`.
struct Plan {
    mb: i32,
    nb: i32,
    nblcks: i32,
    lwreq: i32,
    lwmin: i32,
    mintsz: i32,
}

/// `ceil(num / den)` as written in the reference (`MOD` test).
const fn nblocks(num: i32, den: i32) -> i32 {
    if num % den == 0 {
        num / den
    } else {
        num / den + 1
    }
}

/// The block-size and workspace logic of `geqr`. With `query` the size
/// checks are skipped (the reference's `TSIZE`/`LWORK = -1`).
fn geqr_plan(
    prec: char,
    m: i32,
    n: i32,
    lda: i32,
    tsize: i32,
    lwork: i32,
    query: bool,
) -> Result<Plan> {
    let name = format!("{prec}GEQR ");
    let (mut mb, mut nb) = if m.min(n) > 0 {
        (
            ilaenv(1, &name, " ", m, n, 1, -1),
            ilaenv(1, &name, " ", m, n, 2, -1),
        )
    } else {
        (m, 1)
    };
    if mb > m || mb <= n {
        mb = m;
    }
    if nb > m.min(n) || nb < 1 {
        nb = 1;
    }
    let mintsz = n + 5;
    let nblcks = if mb > n && m > n {
        nblocks(m - n, mb - n)
    } else {
        1
    };
    let lwmin = 1.max(n);
    let lwreq = 1.max(n * nb);
    let mut lminws = false;
    if (tsize < 1.max(nb * n * nblcks + 5) || lwork < lwreq)
        && lwork >= lwmin
        && tsize >= mintsz
        && !query
    {
        if tsize < 1.max(nb * n * nblcks + 5) {
            lminws = true;
            nb = 1;
            mb = m;
        }
        if lwork < lwreq {
            lminws = true;
            nb = 1;
        }
    }
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if m < 0 {
        return bad(1, "M must be non-negative");
    } else if n < 0 {
        return bad(2, "N must be non-negative");
    } else if lda < 1.max(m) {
        return bad(4, "LDA must be at least max(1, M)");
    } else if tsize < 1.max(nb * n * nblcks + 5) && !query && !lminws {
        return bad(6, "T is too small");
    } else if lwork < lwreq && !query && !lminws {
        return bad(8, "WORK is too small");
    }
    Ok(Plan {
        mb,
        nb,
        nblcks,
        lwreq,
        lwmin,
        mintsz,
    })
}

/// The block-size and workspace logic of `gelq`.
fn gelq_plan(
    prec: char,
    m: i32,
    n: i32,
    lda: i32,
    tsize: i32,
    lwork: i32,
    query: bool,
) -> Result<Plan> {
    let name = format!("{prec}GELQ ");
    let (mut mb, mut nb) = if m.min(n) > 0 {
        (
            ilaenv(1, &name, " ", m, n, 1, -1),
            ilaenv(1, &name, " ", m, n, 2, -1),
        )
    } else {
        (1, n)
    };
    if mb > m.min(n) || mb < 1 {
        mb = 1;
    }
    if nb > n || nb <= m {
        nb = n;
    }
    let mintsz = m + 5;
    let nblcks = if nb > m && n > m {
        nblocks(n - m, nb - m)
    } else {
        1
    };
    let fallback = |nb: i32| n <= m || nb <= m || nb >= n;
    let (lwmin, lwopt) = if fallback(nb) {
        (1.max(n), 1.max(mb * n))
    } else {
        (1.max(m), 1.max(mb * m))
    };
    let mut lminws = false;
    if (tsize < 1.max(mb * m * nblcks + 5) || lwork < lwopt)
        && lwork >= lwmin
        && tsize >= mintsz
        && !query
    {
        if tsize < 1.max(mb * m * nblcks + 5) {
            lminws = true;
            mb = 1;
            nb = n;
        }
        if lwork < lwopt {
            lminws = true;
            mb = 1;
        }
    }
    let lwreq = if fallback(nb) {
        1.max(mb * n)
    } else {
        1.max(mb * m)
    };
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if m < 0 {
        return bad(1, "M must be non-negative");
    } else if n < 0 {
        return bad(2, "N must be non-negative");
    } else if lda < 1.max(m) {
        return bad(4, "LDA must be at least max(1, M)");
    } else if tsize < 1.max(mb * m * nblcks + 5) && !query && !lminws {
        return bad(6, "T is too small");
    } else if lwork < lwreq && !query && !lminws {
        return bad(8, "WORK is too small");
    }
    Ok(Plan {
        mb,
        nb,
        nblcks,
        lwreq,
        lwmin,
        mintsz,
    })
}

/// Optimal and minimal `(tsize, lwork)` of `geqr` / `gelq` plus the block
/// sizes (`T(2)`, `T(3)`), as the reference's `-1` / `-2` queries report.
pub(crate) struct Sizes {
    pub(crate) tszo: i32,
    pub(crate) lwo: i32,
    pub(crate) tszm: i32,
    pub(crate) lwm: i32,
    pub(crate) mb: i32,
    pub(crate) nb: i32,
}

/// Query results of `geqr` for a non-empty `m`-by-`n` matrix.
pub(crate) fn qr_sizes(prec: char, m: i32, n: i32) -> Sizes {
    let p = geqr_plan(prec, m, n, 1.max(m), -1, -1, true).expect("valid query");
    Sizes {
        tszo: p.nb * n * p.nblcks + 5,
        lwo: p.lwreq,
        tszm: p.mintsz,
        lwm: p.lwmin,
        mb: p.mb,
        nb: p.nb,
    }
}

/// Query results of `gelq` for a non-empty `m`-by-`n` matrix.
pub(crate) fn lq_sizes(prec: char, m: i32, n: i32) -> Sizes {
    let p = gelq_plan(prec, m, n, 1.max(m), -1, -1, true).expect("valid query");
    Sizes {
        tszo: p.mb * m * p.nblcks + 5,
        lwo: p.lwreq,
        tszm: p.mintsz,
        lwm: p.lwmin,
        mb: p.mb,
        nb: p.nb,
    }
}

macro_rules! geqr_impl {
    ($(#[$doc:meta])* $geqr:ident, $gemqr:ident, $gelq:ident, $gemlq:ident, $geqr_ws:ident, $gelq_ws:ident,
     $t:ty, $prec:expr, $bad:expr, $geqrt:ident, $latsqr:ident, $gemqrt:ident, $lamtsqr:ident,
     $gelqt:ident, $laswlq:ident, $gemlqt:ident, $lamswlq:ident, $wlen:expr) => {
        $(#[$doc])*
        ///
        /// `T` (length `tsize`) receives the block sizes in `T(2)`, `T(3)` and
        /// the reflector factors from `T(6)`; `work` is the scratch space.
        ///
        /// # Errors
        ///
        /// Validates `m` (1), `n` (2), `lda` (4), `t` (6) and `work` (8).
        pub fn $geqr(
            m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, t: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let (tsize, lwork) = (t.get_data().len() as i32, work.get_data().len() as i32);
            let p = geqr_plan($prec, m, n, lda, tsize, lwork, false)?;
            let r = |v: i32| <$t as Scalar>::from_real(v as _);
            t.get_data_mut()[0] = r(p.nb * n * p.nblcks + 5);
            t.get_data_mut()[1] = r(p.mb);
            t.get_data_mut()[2] = r(p.nb);
            work.get_data_mut()[0] = r(p.lwreq);
            if m.min(n) == 0 {
                return Ok(());
            }
            let nbu = p.nb as usize;
            let plain = m <= n || p.mb <= n || p.mb >= m;
            let cols = if plain { n as usize } else { n as usize * p.nblcks as usize };
            let mut tb = block(t.get_data(), 5, nbu, nbu, cols);
            if plain {
                $geqrt(m, n, p.nb, a, lda, &mut tb, p.nb, work)?;
            } else {
                $latsqr(m, n, p.mb, p.nb, a, lda, &mut tb, p.nb, work)?;
            }
            put_block(t.get_data_mut(), 5, nbu, nbu, cols, &tb);
            work.get_data_mut()[0] = r(p.lwreq);
            Ok(())
        }

        /// Applies the `Q` of `geqr` (as stored in `a` and `t`) to `c`.
        ///
        /// # Errors
        ///
        /// Validates the arguments at their reference positions.
        pub fn $gemqr(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, a: &FortranArray<$t>, lda: i32,
            t: &FortranArray<$t>, c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let left = side == Side::Left;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if trans == $bad {
                return bad(2, "wrong TRANS for this precision");
            }
            let tsize = t.get_data().len() as i32;
            let lwork = work.get_data().len() as i32;
            let (mb, nb) = if tsize >= 3 {
                (num_core::ToPrimitive::to_i32(&t.get_data()[1].real_part()).unwrap_or(0), num_core::ToPrimitive::to_i32(&t.get_data()[2].real_part()).unwrap_or(0))
            } else {
                (0, 0)
            };
            let (lw, mn) = if left { (n * nb, m) } else { (mb * nb, n) };
            let lwmin = if m.min(n).min(k) == 0 { 1 } else { 1.max(lw) };
            if m < 0 {
                return bad(3, "M must be non-negative");
            } else if n < 0 {
                return bad(4, "N must be non-negative");
            } else if k < 0 || k > mn {
                return bad(5, "K must be in 0..=Q");
            } else if lda < 1.max(mn) {
                return bad(7, "LDA must be at least max(1, Q)");
            } else if tsize < 5 {
                return bad(9, "T is too small");
            } else if ldc < 1.max(m) {
                return bad(11, "LDC must be at least max(1, M)");
            } else if lwork < lwmin {
                return bad(13, "WORK is too small");
            }
            if nb < 1 {
                return bad(9, "T does not hold a valid factorization");
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            if m.min(n).min(k) == 0 {
                return Ok(());
            }
            let nbu = nb as usize;
            let cols = (tsize as usize - 5) / nbu;
            let tw = block(t.get_data(), 5, nbu, nbu, cols);
            if (left && m <= k) || (!left && n <= k) || mb <= k || mb >= m.max(n).max(k) {
                $gemqrt(side, trans, m, n, k, nb, a, lda, &tw, nb, c, ldc, work)?;
            } else {
                $lamtsqr(side, trans, m, n, k, mb, nb, a, lda, &tw, nb, c, ldc, work)?;
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            Ok(())
        }

        /// LQ factorization with automatically chosen blocking; see `geqr`.
        ///
        /// # Errors
        ///
        /// Validates `m` (1), `n` (2), `lda` (4), `t` (6) and `work` (8).
        pub fn $gelq(
            m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, t: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let (tsize, lwork) = (t.get_data().len() as i32, work.get_data().len() as i32);
            let p = gelq_plan($prec, m, n, lda, tsize, lwork, false)?;
            let r = |v: i32| <$t as Scalar>::from_real(v as _);
            t.get_data_mut()[0] = r(p.mb * m * p.nblcks + 5);
            t.get_data_mut()[1] = r(p.mb);
            t.get_data_mut()[2] = r(p.nb);
            work.get_data_mut()[0] = r(p.lwreq);
            if m.min(n) == 0 {
                return Ok(());
            }
            let mbu = p.mb as usize;
            let plain = n <= m || p.nb <= m || p.nb >= n;
            let cols = if plain { m as usize } else { m as usize * p.nblcks as usize };
            let mut tb = block(t.get_data(), 5, mbu, mbu, cols);
            if plain {
                $gelqt(m, n, p.mb, a, lda, &mut tb, p.mb, work)?;
            } else {
                $laswlq(m, n, p.mb, p.nb, a, lda, &mut tb, p.mb, work)?;
            }
            put_block(t.get_data_mut(), 5, mbu, mbu, cols, &tb);
            work.get_data_mut()[0] = r(p.lwreq);
            Ok(())
        }

        /// Applies the `Q` of `gelq` (as stored in `a` and `t`) to `c`.
        ///
        /// # Errors
        ///
        /// Validates the arguments at their reference positions.
        pub fn $gemlq(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, a: &FortranArray<$t>, lda: i32,
            t: &FortranArray<$t>, c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let left = side == Side::Left;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if trans == $bad {
                return bad(2, "wrong TRANS for this precision");
            }
            let tsize = t.get_data().len() as i32;
            let lwork = work.get_data().len() as i32;
            let (mb, nb) = if tsize >= 3 {
                (num_core::ToPrimitive::to_i32(&t.get_data()[1].real_part()).unwrap_or(0), num_core::ToPrimitive::to_i32(&t.get_data()[2].real_part()).unwrap_or(0))
            } else {
                (0, 0)
            };
            let (lw, mn) = if left { (n * mb, m) } else { (m * mb, n) };
            let lwmin = if m.min(n).min(k) == 0 { 1 } else { 1.max(lw) };
            if m < 0 {
                return bad(3, "M must be non-negative");
            } else if n < 0 {
                return bad(4, "N must be non-negative");
            } else if k < 0 || k > mn {
                return bad(5, "K must be in 0..=Q");
            } else if lda < 1.max(k) {
                return bad(7, "LDA must be at least max(1, K)");
            } else if tsize < 5 {
                return bad(9, "T is too small");
            } else if ldc < 1.max(m) {
                return bad(11, "LDC must be at least max(1, M)");
            } else if lwork < lwmin {
                return bad(13, "WORK is too small");
            }
            if mb < 1 {
                return bad(9, "T does not hold a valid factorization");
            }
            // zgemlq (only) reports LW rather than LWMIN in WORK(1)
            let wfinal = if $wlen { lw } else { lwmin };
            work.get_data_mut()[0] = <$t as Scalar>::from_real(wfinal as _);
            if m.min(n).min(k) == 0 {
                return Ok(());
            }
            let mbu = mb as usize;
            let cols = (tsize as usize - 5) / mbu;
            let tw = block(t.get_data(), 5, mbu, mbu, cols);
            if (left && m <= k) || (!left && n <= k) || nb <= k || nb >= m.max(n).max(k) {
                $gemlqt(side, trans, m, n, k, mb, a, lda, &tw, mb, c, ldc, work)?;
            } else {
                $lamswlq(side, trans, m, n, k, mb, nb, a, lda, &tw, mb, c, ldc, work)?;
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(wfinal as _);
            Ok(())
        }

        /// Optimal `(tsize, lwork)` for `geqr` (the reference's `-1` queries).
        #[must_use]
        pub fn $geqr_ws(m: i32, n: i32) -> (i32, i32) {
            geqr_plan($prec, m, n, 1.max(m), -1, -1, true)
                .map_or((1, 1), |p| (1.max(p.nb * n * p.nblcks + 5), p.lwreq))
        }

        /// Optimal `(tsize, lwork)` for `gelq` (the reference's `-1` queries).
        #[must_use]
        pub fn $gelq_ws(m: i32, n: i32) -> (i32, i32) {
            gelq_plan($prec, m, n, 1.max(m), -1, -1, true)
                .map_or((1, 1), |p| (1.max(p.mb * m * p.nblcks + 5), p.lwreq))
        }
    };
}

geqr_impl!(
    /// Real Single Precision implementation of geqr
    sgeqr,
    sgemqr,
    sgelq,
    sgemlq,
    sgeqr_work_size,
    sgelq_work_size,
    f32,
    'S',
    Trans::ConjugateTranspose,
    sgeqrt,
    slatsqr,
    sgemqrt,
    slamtsqr,
    sgelqt,
    slaswlq,
    sgemlqt,
    slamswlq,
    false
);
geqr_impl!(
    /// Real Double Precision implementation of geqr
    dgeqr,
    dgemqr,
    dgelq,
    dgemlq,
    dgeqr_work_size,
    dgelq_work_size,
    f64,
    'D',
    Trans::ConjugateTranspose,
    dgeqrt,
    dlatsqr,
    dgemqrt,
    dlamtsqr,
    dgelqt,
    dlaswlq,
    dgemlqt,
    dlamswlq,
    false
);
geqr_impl!(
    /// Complex Single Precision implementation of geqr
    cgeqr,
    cgemqr,
    cgelq,
    cgemlq,
    cgeqr_work_size,
    cgelq_work_size,
    Complex<f32>,
    'C',
    Trans::Transpose,
    cgeqrt,
    clatsqr,
    cgemqrt,
    clamtsqr,
    cgelqt,
    claswlq,
    cgemlqt,
    clamswlq,
    false
);
geqr_impl!(
    /// Complex Double Precision implementation of geqr
    zgeqr,
    zgemqr,
    zgelq,
    zgemlq,
    zgeqr_work_size,
    zgelq_work_size,
    Complex<f64>,
    'Z',
    Trans::Transpose,
    zgeqrt,
    zlatsqr,
    zgemqrt,
    zlamtsqr,
    zgelqt,
    zlaswlq,
    zgemlqt,
    zlamswlq,
    true
);
