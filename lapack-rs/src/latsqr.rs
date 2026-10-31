//! Tall-skinny QR factorization and the application of its `Q`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `latsqr` factors an `m`-by-`n` matrix (`m >= n`) by QR, processing row
//! blocks of height `mb` with `geqrt` and `tpqrt`; `lamtsqr` applies its `Q`.
//!
//! # Arguments
//! - `m`, `n`, `mb`, `nb`, `a`, `lda`, `t`, `ldt`: The matrix, the row block
//!   size, the column block size and the block reflector factors.
//! - `work`: Scratch of at least `n * nb` (`latsqr`) entries.
//!
//! # Errors
//! `latsqr`: `m` (1), `n` (2), `mb` (3), `nb` (4), `lda` (6), `ldt` (8),
//! `work` (10). `lamtsqr`: argument positions as in the reference.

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
use crate::gemqrt::{cgemqrt, dgemqrt, sgemqrt, zgemqrt};
use crate::geqrt::{cgeqrt, dgeqrt, sgeqrt, zgeqrt};
use crate::helpers::blocks::{block, put_block};
use crate::options::{Side, Trans};
use crate::tpqrt::{ctpmqrt, ctpqrt, dtpmqrt, dtpqrt, stpmqrt, stpqrt, ztpmqrt, ztpqrt};

macro_rules! latsqr_impl {
    ($(#[$doc:meta])* $name:ident, $mname:ident, $t:ty, $bad:expr, $geqrt:ident, $tpqrt:ident,
     $gemqrt:ident, $tpmqrt:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, mb: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32,
            t: &mut FortranArray<$t>, ldt: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let lwmin = if m.min(n) == 0 { 1 } else { n * nb };
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if m < 0 {
                return bad(1, "M must be non-negative");
            } else if n < 0 || m < n {
                return bad(2, "N must be in 0..=M");
            } else if mb < 1 {
                return bad(3, "MB must be at least 1");
            } else if nb < 1 || (nb > n && n > 0) {
                return bad(4, "NB must be in 1..=N");
            } else if lda < 1.max(m) {
                return bad(6, "LDA must be at least max(1, M)");
            } else if ldt < nb {
                return bad(8, "LDT must be at least NB");
            } else if lwork < lwmin {
                return bad(10, "LWORK is too small");
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            if m.min(n) == 0 {
                return Ok(());
            }
            if mb <= n || mb >= m {
                return $geqrt(m, n, nb, a, lda, t, ldt, work);
            }
            let (nu, ldau, ldtu, nbu) = (n as usize, lda as usize, ldt as usize, nb as usize);
            let kk = (m - n) % (mb - n);
            let ii = m - kk + 1;
            {
                let mut ab = block(a.get_data(), 0, ldau, mb as usize, nu);
                let mut tb = block(t.get_data(), 0, ldtu, nbu, nu);
                $geqrt(mb, n, nb, &mut ab, mb, &mut tb, nb, work)?;
                put_block(a.get_data_mut(), 0, ldau, mb as usize, nu, &ab);
                put_block(t.get_data_mut(), 0, ldtu, nbu, nu, &tb);
            }
            let mut step = |rows: i32, start: i32, ctr: i32| -> Result<()> {
                let ru = rows as usize;
                let toff = ctr as usize * nu * ldtu;
                let mut a1 = block(a.get_data(), 0, ldau, nu, nu);
                let mut b1 = block(a.get_data(), (start - 1) as usize, ldau, ru, nu);
                let mut tb = block(t.get_data(), toff, ldtu, nbu, nu);
                $tpqrt(rows, n, 0, nb, &mut a1, n, &mut b1, rows, &mut tb, nb, work)?;
                put_block(a.get_data_mut(), 0, ldau, nu, nu, &a1);
                put_block(a.get_data_mut(), (start - 1) as usize, ldau, ru, nu, &b1);
                put_block(t.get_data_mut(), toff, ldtu, nbu, nu, &tb);
                Ok(())
            };
            let mut ctr = 1;
            let mut i = mb + 1;
            while i <= ii - mb + n {
                step(mb - n, i, ctr)?;
                ctr += 1;
                i += mb - n;
            }
            if ii <= m {
                step(kk, ii, ctr)?;
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            Ok(())
        }

        /// Applies the `Q` of the tall-skinny QR to `c`.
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
            // the complex reference sizes the right-side workspace by M, not MB
            let cplx = std::mem::size_of::<$t>() != std::mem::size_of::<<$t as Scalar>::Real>();
            let (lw, q) = if left { (n * nb, m) } else { ((if cplx { m } else { mb }) * nb, n) };
            let lwmin = if m.min(n).min(k) == 0 { 1 } else { 1.max(lw) };
            let lwork = work.get_data().len() as i32;
            if m < k {
                return bad(3, "M must be at least K");
            } else if n < 0 {
                return bad(4, "N must be non-negative");
            } else if k < 0 {
                return bad(5, "K must be non-negative");
            } else if k < nb || nb < 1 {
                return bad(7, "NB must be in 1..=K");
            } else if lda < 1.max(q) {
                return bad(9, "LDA must be at least max(1, Q)");
            } else if ldt < 1.max(nb) {
                return bad(11, "LDT must be at least NB");
            } else if ldc < 1.max(m) {
                return bad(13, "LDC must be at least max(1, M)");
            } else if lwork < lwmin {
                return bad(15, "LWORK is too small");
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as _);
            if m.min(n).min(k) == 0 {
                return Ok(());
            }
            if mb <= k || mb >= m.max(n).max(k) {
                return $gemqrt(side, trans, m, n, k, nb, a, lda, t, ldt, c, ldc, work);
            }
            let (ldau, ldtu, ldcu, ku, nbu) =
                (lda as usize, ldt as usize, ldc as usize, k as usize, nb as usize);
            let (mu, nu) = (m as usize, n as usize);
            // TPMQRT of the reflectors in rows `ai..` of A (`rows` of them) on the
            // pair (first K rows/cols of C, `rows` rows/cols of C at `ai`).
            let tp = |rows: i32, ai: i32, ctr: i32, c: &mut FortranArray<$t>,
                      work: &mut FortranArray<$t>| -> Result<()> {
                let ru = rows as usize;
                let v = block(a.get_data(), (ai - 1) as usize, ldau, ru, ku);
                let tb = block(t.get_data(), ctr as usize * ku * ldtu, ldtu, nbu, ku);
                let aoff = (ai - 1) as usize;
                if left {
                    let mut ca = block(c.get_data(), 0, ldcu, ku, nu);
                    let mut cb = block(c.get_data(), aoff, ldcu, ru, nu);
                    $tpmqrt(side, trans, rows, n, k, 0, nb, &v, rows, &tb, nb, &mut ca, k, &mut cb, rows, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, ku, nu, &ca);
                    put_block(c.get_data_mut(), aoff, ldcu, ru, nu, &cb);
                } else {
                    let mut ca = block(c.get_data(), 0, ldcu, mu, ku);
                    let mut cb = block(c.get_data(), aoff * ldcu, ldcu, mu, ru);
                    $tpmqrt(side, trans, m, rows, k, 0, nb, &v, rows, &tb, nb, &mut ca, m, &mut cb, m, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, mu, ku, &ca);
                    put_block(c.get_data_mut(), aoff * ldcu, ldcu, mu, ru, &cb);
                }
                Ok(())
            };
            // GEMQRT on the leading `mb` rows (left) or columns (right) of C.
            let ge = |c: &mut FortranArray<$t>, work: &mut FortranArray<$t>| -> Result<()> {
                let mbu = mb as usize;
                let v = block(a.get_data(), 0, ldau, mbu, ku);
                let tb = block(t.get_data(), 0, ldtu, nbu, ku);
                if left {
                    let mut cb = block(c.get_data(), 0, ldcu, mbu, nu);
                    $gemqrt(side, trans, mb, n, k, nb, &v, mb, &tb, nb, &mut cb, mb, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, mbu, nu, &cb);
                } else {
                    let mut cb = block(c.get_data(), 0, ldcu, mu, mbu);
                    $gemqrt(side, trans, m, mb, k, nb, &v, mb, &tb, nb, &mut cb, m, work)?;
                    put_block(c.get_data_mut(), 0, ldcu, mu, mbu, &cb);
                }
                Ok(())
            };
            let len = if left { m } else { n };
            let kk = (len - k) % (mb - k);
            if left == notran {
                // Left/NoTrans and Right/Trans: last block first.
                let mut ctr = (len - k) / (mb - k);
                let ii = if kk > 0 {
                    let ii = len - kk + 1;
                    tp(kk, ii, ctr, c, work)?;
                    ii
                } else {
                    len + 1
                };
                let mut i = ii - (mb - k);
                while i > mb {
                    ctr -= 1;
                    tp(mb - k, i, ctr, c, work)?;
                    i -= mb - k;
                }
                ge(c, work)?;
            } else {
                // Left/Trans and Right/NoTrans: first block first.
                let ii = len - kk + 1;
                let mut ctr = 1;
                ge(c, work)?;
                let mut i = mb + 1;
                while i <= ii - mb + k {
                    tp(mb - k, i, ctr, c, work)?;
                    ctr += 1;
                    i += mb - k;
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

latsqr_impl!(
    /// Real Single Precision implementation of latsqr
    slatsqr,
    slamtsqr,
    f32,
    Trans::ConjugateTranspose,
    sgeqrt,
    stpqrt,
    sgemqrt,
    stpmqrt
);
latsqr_impl!(
    /// Real Double Precision implementation of latsqr
    dlatsqr,
    dlamtsqr,
    f64,
    Trans::ConjugateTranspose,
    dgeqrt,
    dtpqrt,
    dgemqrt,
    dtpmqrt
);
latsqr_impl!(
    /// Complex Single Precision implementation of latsqr
    clatsqr,
    clamtsqr,
    Complex<f32>,
    Trans::Transpose,
    cgeqrt,
    ctpqrt,
    cgemqrt,
    ctpmqrt
);
latsqr_impl!(
    /// Complex Double Precision implementation of latsqr
    zlatsqr,
    zlamtsqr,
    Complex<f64>,
    Trans::Transpose,
    zgeqrt,
    ztpqrt,
    zgemqrt,
    ztpmqrt
);
