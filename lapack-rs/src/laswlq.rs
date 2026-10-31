//! Short-wide LQ factorization and the application of its `Q`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laswlq` factors an `m`-by-`n` matrix (`n >= m`) by LQ, processing column
//! blocks of width `nb` with `gelqt` and `tplqt`; `lamswlq` applies its `Q`.
//!
//! # Arguments
//! - `m`, `n`, `mb`, `nb`, `a`, `lda`, `t`, `ldt`: The matrix, the row block
//!   size, the column block size and the block reflector factors.
//! - `work`: Scratch of at least `m * mb` (`laswlq`) entries.
//!
//! # Errors
//! `laswlq`: `m` (1), `n` (2), `mb` (3), `nb` (4), `lda` (6), `ldt` (8),
//! `work` (10). `lamswlq`: argument positions as in the reference.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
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
use crate::helpers::blocks::{block, put_block};
use crate::options::{Side, Trans};
use crate::tplqt::{ctplqt, ctpmlqt, dtplqt, dtpmlqt, stplqt, stpmlqt, ztplqt, ztpmlqt};

macro_rules! laswlq_impl {
    ($(#[$doc:meta])* $name:ident, $mname:ident, $t:ty, $bad:expr, $gelqt:ident, $tplqt:ident,
     $gemlqt:ident, $tpmlqt:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, mb: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32,
            t: &mut FortranArray<$t>, ldt: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let lwmin = if m.min(n) == 0 { 1 } else { m * mb };
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if m < 0 {
                return bad(1, "M must be non-negative");
            } else if n < 0 || n < m {
                return bad(2, "N must be at least M");
            } else if mb < 1 || (mb > m && m > 0) {
                return bad(3, "MB must be in 1..=M");
            } else if nb <= 0 {
                return bad(4, "NB must be positive");
            } else if lda < 1.max(m) {
                return bad(6, "LDA must be at least max(1, M)");
            } else if ldt < mb {
                return bad(8, "LDT must be at least MB");
            } else if lwork < lwmin {
                return bad(10, "LWORK is too small");
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            if m.min(n) == 0 {
                return Ok(());
            }
            if m >= n || nb <= m || nb >= n {
                return $gelqt(m, n, mb, a, lda, t, ldt, work);
            }
            let (mu, ldau, ldtu, mbu, nbu) = (m as usize, lda as usize, ldt as usize, mb as usize, nb as usize);
            let kk = (n - m) % (nb - m);
            let ii = n - kk + 1;
            {
                let mut ab = block(a.get_data(), 0, ldau, mu, nbu);
                let mut tb = block(t.get_data(), 0, ldtu, mbu, mu);
                $gelqt(m, nb, mb, &mut ab, m, &mut tb, mb, work)?;
                put_block(a.get_data_mut(), 0, ldau, mu, nbu, &ab);
                put_block(t.get_data_mut(), 0, ldtu, mbu, mu, &tb);
            }
            let mut step = |cols: i32, start: i32, ctr: i32| -> Result<()> {
                let cu = cols as usize;
                let toff = ctr as usize * mu * ldtu;
                let mut a1 = block(a.get_data(), 0, ldau, mu, mu);
                let mut b1 = block(a.get_data(), (start - 1) as usize * ldau, ldau, mu, cu);
                let mut tb = block(t.get_data(), toff, ldtu, mbu, mu);
                $tplqt(m, cols, 0, mb, &mut a1, m, &mut b1, m, &mut tb, mb, work)?;
                put_block(a.get_data_mut(), 0, ldau, mu, mu, &a1);
                put_block(a.get_data_mut(), (start - 1) as usize * ldau, ldau, mu, cu, &b1);
                put_block(t.get_data_mut(), toff, ldtu, mbu, mu, &tb);
                Ok(())
            };
            let mut ctr = 1;
            let mut i = nb + 1;
            while i <= ii - nb + m {
                step(nb - m, i, ctr)?;
                ctr += 1;
                i += nb - m;
            }
            if ii <= n {
                step(kk, ii, ctr)?;
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            Ok(())
        }

        /// Applies the `Q` of the short-wide LQ to `c`.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $mname(
            side: Side, trans: Trans, m: i32, n: i32, k: i32, mb: i32, nb: i32,
            a: &FortranArray<$t>, lda: i32, t: &FortranArray<$t>, ldt: i32,
            c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let left = side == Side::Left;
            let notran = trans == Trans::NoTranspose;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if trans == $bad {
                return bad(2, "wrong TRANS for this precision");
            }
            let lw = if left { n * mb } else { m * mb };
            let lwmin = if m.min(n).min(k) == 0 { 1 } else { 1.max(lw) };
            let lwork = work.get_data().len() as i32;
            if k < 0 {
                return bad(5, "K must be non-negative");
            } else if m < k {
                return bad(3, "M must be at least K");
            } else if n < 0 {
                return bad(4, "N must be non-negative");
            } else if k < mb || mb < 1 {
                return bad(6, "MB must be in 1..=K");
            } else if lda < 1.max(k) {
                return bad(9, "LDA must be at least max(1, K)");
            } else if ldt < 1.max(mb) {
                return bad(11, "LDT must be at least MB");
            } else if ldc < 1.max(m) {
                return bad(13, "LDC must be at least max(1, M)");
            } else if lwork < lwmin {
                return bad(15, "LWORK is too small");
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            if m.min(n).min(k) == 0 {
                return Ok(());
            }
            if nb <= k || nb >= m.max(n).max(k) {
                return $gemlqt(side, trans, m, n, k, mb, a, lda, t, ldt, c, ldc, work);
            }
            let (ldau, ldtu, ldcu, ku, mbu, nbu) =
                (lda as usize, ldt as usize, ldc as usize, k as usize, mb as usize, nb as usize);
            let (mu, nu) = (m as usize, n as usize);
            // TPMLQT of the reflector rows in columns `ai..` of A (`len` of them) on the
            // pair (first K rows/cols of C, `len` rows/cols of C at `ai`).
            let tp = |len: i32, ai: i32, ctr: i32, c: &mut FortranArray<$t>,
                      work: &mut FortranArray<$t>| -> Result<()> {
                let lu = len as usize;
                let aoff = (ai - 1) as usize;
                let v = block(a.get_data(), aoff * ldau, ldau, ku, lu);
                let tb = block(t.get_data(), ctr as usize * ku * ldtu, ldtu, mbu, ku);
                if left {
                    let mut ca = block(c.get_data(), 0, ldcu, ku, nu);
                    let mut cb = block(c.get_data(), aoff, ldcu, lu, nu);
                    $tpmlqt(side, trans, len, n, k, 0, mb, &v, k, &tb, mb, &mut ca, k, &mut cb, len, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, ku, nu, &ca);
                    put_block(c.get_data_mut(), aoff, ldcu, lu, nu, &cb);
                } else {
                    let mut ca = block(c.get_data(), 0, ldcu, mu, ku);
                    let mut cb = block(c.get_data(), aoff * ldcu, ldcu, mu, lu);
                    $tpmlqt(side, trans, m, len, k, 0, mb, &v, k, &tb, mb, &mut ca, m, &mut cb, m, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, mu, ku, &ca);
                    put_block(c.get_data_mut(), aoff * ldcu, ldcu, mu, lu, &cb);
                }
                Ok(())
            };
            // GEMLQT on the leading `nb` rows (left) or columns (right) of C.
            let ge = |c: &mut FortranArray<$t>, work: &mut FortranArray<$t>| -> Result<()> {
                let v = block(a.get_data(), 0, ldau, ku, nbu);
                let tb = block(t.get_data(), 0, ldtu, mbu, ku);
                if left {
                    let mut cb = block(c.get_data(), 0, ldcu, nbu, nu);
                    $gemlqt(side, trans, nb, n, k, mb, &v, k, &tb, mb, &mut cb, nb, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, nbu, nu, &cb);
                } else {
                    let mut cb = block(c.get_data(), 0, ldcu, mu, nbu);
                    $gemlqt(side, trans, m, nb, k, mb, &v, k, &tb, mb, &mut cb, m, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, mu, nbu, &cb);
                }
                Ok(())
            };
            let len = if left { m } else { n };
            let kk = (len - k) % (nb - k);
            if left != notran {
                // Left/Trans and Right/NoTrans: last block first.
                let mut ctr = (len - k) / (nb - k);
                let ii = if kk > 0 {
                    let ii = len - kk + 1;
                    tp(kk, ii, ctr, c, work)?;
                    ii
                } else {
                    len + 1
                };
                let mut i = ii - (nb - k);
                while i > nb {
                    ctr -= 1;
                    tp(nb - k, i, ctr, c, work)?;
                    i -= nb - k;
                }
                ge(c, work)?;
            } else {
                // Left/NoTrans and Right/Trans: first block first.
                let ii = len - kk + 1;
                let mut ctr = 1;
                ge(c, work)?;
                let mut i = nb + 1;
                while i <= ii - nb + k {
                    tp(nb - k, i, ctr, c, work)?;
                    ctr += 1;
                    i += nb - k;
                }
                if ii <= len {
                    tp(kk, ii, ctr, c, work)?;
                }
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            Ok(())
        }
    };
}

laswlq_impl!(
    /// Real Single Precision implementation of laswlq
    slaswlq,
    slamswlq,
    f32,
    Trans::ConjugateTranspose,
    sgelqt,
    stplqt,
    sgemlqt,
    stpmlqt
);
laswlq_impl!(
    /// Real Double Precision implementation of laswlq
    dlaswlq,
    dlamswlq,
    f64,
    Trans::ConjugateTranspose,
    dgelqt,
    dtplqt,
    dgemlqt,
    dtpmlqt
);
laswlq_impl!(
    /// Complex Single Precision implementation of laswlq
    claswlq,
    clamswlq,
    Complex<f32>,
    Trans::Transpose,
    cgelqt,
    ctplqt,
    cgemlqt,
    ctpmlqt
);
laswlq_impl!(
    /// Complex Double Precision implementation of laswlq
    zlaswlq,
    zlamswlq,
    Complex<f64>,
    Trans::Transpose,
    zgelqt,
    ztplqt,
    zgemlqt,
    ztpmlqt
);
