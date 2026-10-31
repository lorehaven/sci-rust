//! Applies the orthogonal/unitary `Q` or `P` determined by
//! [`crate::gebrd`] to a general matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! If `vect` is [`Vect::Q`], `ormbr` overwrites the `m` by `n` matrix `C`
//! with `Q*C`, `Qᴴ*C`, `C*Q` or `C*Qᴴ`. If `vect` is [`Vect::P`], it
//! overwrites `C` with `P*C`, `Pᴴ*C`, `C*P` or `C*Pᴴ`. Here `Q` and `Pᴴ` are
//! the matrices determined by `gebrd` when reducing an `nq` by `k` matrix
//! `A` to bidiagonal form `A = Q*B*Pᴴ`.
//!
//! The real forms are `*ORMBR` (transpose `T`), the complex forms `*UNMBR`
//! (conjugate transpose `C`): this crate exports `sormbr`, `dormbr`,
//! `cunmbr`, `zunmbr`.
//!
//! # Arguments
//! - `vect`: Apply `Q` or `P`.
//! - `side`, `trans`: Apply from the left or right, with or without
//!   (conjugate) transposition.
//! - `m`, `n`: The dimensions of `C`.
//! - `k`: If `vect` is `Q`, the number of columns in the original matrix
//!   reduced by `gebrd`; if `P`, the number of rows.
//! - `a`: The vectors defining the reflectors, as returned by `gebrd`
//!   (`nq` by `min(nq, k)` for `Q`, `min(nq, k)` by `nq` for `P`, where
//!   `nq = m` for `Left` and `n` for `Right`).
//! - `lda`: Leading dimension of `A`: `>= max(1, nq)` for `Q`,
//!   `>= max(1, min(nq, k))` for `P`.
//! - `tau`: The scalar factors of the reflectors.
//! - `c`: `[in,out]` - the matrix to transform.
//! - `ldc`: Leading dimension of `C`, `>= max(1, m)`.
//! - `work`: Scratch; its length drives the blocking of the inner
//!   [`crate::ormqr`]/[`crate::ormlq`] exactly as the reference's `LWORK`
//!   does (minimum `max(1, n)` for `Left`, `max(1, m)` for `Right`).
//!
//! # Errors
//! Validates `m` (4), `n` (5), `k` (6), `lda` (8) and `ldc` (11) in the
//! reference's order, and rejects the wrong transpose letter for the
//! precision (3). The reference's `VECT`/`SIDE` checks cannot occur.
//!
//! # Note
//! For `Q` with `nq < k`, and for `P` with `nq <= k`, the reflectors are
//! shifted by one position, so the inner routine is applied to a block of
//! `A` and of `C` that the reference addresses as `A(2,1)`/`A(1,2)` and
//! `C(i1,i2)`. This crate's applicators take whole arrays, so those blocks
//! are copied to compact buffers and (for `C`) copied back afterwards. For
//! `P` the transpose is flipped (`N` <-> `T`/`C`), since `P` is stored as
//! LQ reflectors. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::set_work1;
use crate::options::{Side, Trans, Vect};
use crate::ormlq::{cunmlq, dormlq, sormlq, zunmlq};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};

type Apply<T> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! ormbr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $qr:ident, $lq:ident, $qrn:literal, $lqn:literal, $bad:expr, $flip:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            vect: Vect,
            side: Side,
            trans: Trans,
            m: i32,
            n: i32,
            k: i32,
            a: &FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            c: &mut FortranArray<$t>,
            ldc: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(3, "wrong TRANS for this precision"));
            }
            ormbr(vect, side, trans, m, n, k, a, lda, tau, c, ldc, work, $qr, $lq, $flip)?;
            // WORK(1) = LWKOPT (1 for an empty matrix)
            let lwkopt = if m == 0 || n == 0 {
                1
            } else {
                ormbr_size(vect, side, trans, m, n, $qrn, $lqn)
            };
            set_work1(work, lwkopt);
            Ok(())
        }
    };
}

ormbr_wrapper!(
    /// Real Single Precision implementation of `ormbr`
    sormbr,
    f32,
    sormqr,
    sormlq,
    "SORMQR",
    "SORMLQ",
    Trans::ConjugateTranspose,
    Trans::Transpose
);
ormbr_wrapper!(
    /// Real Double Precision implementation of `ormbr`
    dormbr,
    f64,
    dormqr,
    dormlq,
    "DORMQR",
    "DORMLQ",
    Trans::ConjugateTranspose,
    Trans::Transpose
);
ormbr_wrapper!(
    /// Complex Single Precision implementation of `unmbr`
    cunmbr,
    num_core::complex::Complex<f32>,
    cunmqr,
    cunmlq,
    "CUNMQR",
    "CUNMLQ",
    Trans::Transpose,
    Trans::ConjugateTranspose
);
ormbr_wrapper!(
    /// Complex Double Precision implementation of `unmbr`
    zunmbr,
    num_core::complex::Complex<f64>,
    zunmqr,
    zunmlq,
    "ZUNMQR",
    "ZUNMLQ",
    Trans::Transpose,
    Trans::ConjugateTranspose
);

/// Copies the `rows x cols` block at 0-based `(r0, c0)` (leading dimension
/// `ld`) out of `data`.
#[allow(clippy::cast_sign_loss)]
fn copy_block<T: Number>(
    data: &[T],
    ld: i32,
    (r0, c0): (i32, i32),
    (rows, cols): (i32, i32),
) -> FortranArray<T> {
    let (ld, r0, c0, rows, cols) = (
        ld as usize,
        r0 as usize,
        c0 as usize,
        rows as usize,
        cols as usize,
    );
    let mut buf = Vec::with_capacity(rows * cols);
    for j in 0..cols {
        for i in 0..rows {
            buf.push(data[(c0 + j) * ld + r0 + i]);
        }
    }
    FortranArray::new(&buf, &[rows, cols])
}

#[allow(clippy::too_many_arguments, clippy::cast_sign_loss)]
fn ormbr<T: Scalar<Real = R> + Number, R: RealScalar>(
    vect: Vect,
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    ormqr: Apply<T>,
    ormlq: Apply<T>,
    flipped: Trans,
) -> Result<()> {
    let applyq = vect == Vect::Q;
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let nq = if left { m } else { n };

    if m < 0 {
        return Err(LapackError::invalid_argument(4, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(6, "K must be non-negative"));
    }
    if (applyq && lda < 1.max(nq)) || (!applyq && lda < 1.max(nq.min(k))) {
        return Err(LapackError::invalid_argument(8, "LDA too small"));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            11,
            "LDC must be at least max(1, M)",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }

    // Block of C the shifted application targets: C(i1,i2), mi x ni.
    let (mi, ni, i1, i2) = if left {
        (m - 1, n, 1, 0)
    } else {
        (m, n - 1, 0, 1)
    };

    // Applies `f` to the shifted blocks: A block copied compactly, C block
    // copied out, transformed and copied back.
    let mut shifted = |ablk: FortranArray<T>,
                       lda_blk: i32,
                       nk: i32,
                       f: Apply<T>,
                       tr: Trans,
                       work: &mut FortranArray<T>|
     -> Result<()> {
        let mut cblk = copy_block(c.get_data(), ldc, (i1, i2), (mi, ni));
        f(
            side, tr, mi, ni, nk, &ablk, lda_blk, tau, &mut cblk, mi, work,
        )?;
        let (ldcu, mu, nu) = (ldc as usize, mi as usize, ni as usize);
        let cd = c.get_data_mut();
        let out = cblk.get_data();
        for j in 0..nu {
            for i in 0..mu {
                cd[(i2 as usize + j) * ldcu + i1 as usize + i] = out[j * mu + i];
            }
        }
        Ok(())
    };

    if applyq {
        // Apply Q.
        if nq >= k {
            // Q was determined by a call to gebrd with nq >= k.
            ormqr(side, trans, m, n, k, a, lda, tau, c, ldc, work)?;
        } else if nq > 1 {
            // Q was determined by a call to gebrd with nq < k: reflectors
            // are stored one row down, A(2,1).
            let ablk = copy_block(a.get_data(), lda, (1, 0), (nq - 1, nq - 1));
            shifted(ablk, nq - 1, nq - 1, ormqr, trans, work)?;
        }
    } else {
        // Apply Pᴴ: P is stored as LQ reflectors, so the transpose flips.
        let transt = if notran { flipped } else { Trans::NoTranspose };
        if nq > k {
            // P was determined by a call to gebrd with nq > k.
            ormlq(side, transt, m, n, k, a, lda, tau, c, ldc, work)?;
        } else if nq > 1 {
            // P was determined by a call to gebrd with nq <= k: reflectors
            // are stored one column right, A(1,2).
            let ablk = copy_block(a.get_data(), lda, (0, 1), (nq - 1, nq - 1));
            shifted(ablk, nq - 1, nq - 1, ormlq, transt, work)?;
        }
    }
    Ok(())
}

/// The reference's optimal `LWORK` (`NW*NB`) for `ormbr`/`unmbr`; `name` is
/// the inner routine's LAPACK name (`"DORMQR"`, `"ZUNMLQ"`, ...).
fn ormbr_size(vect: Vect, side: Side, trans: Trans, m: i32, n: i32, qr: &str, lq: &str) -> i32 {
    let (left, nw) = match side {
        Side::Left => (true, 1.max(n)),
        Side::Right => (false, 1.max(m)),
    };
    let name = if vect == Vect::Q { qr } else { lq };
    let opts = format!("{}{}", side.to_char(), trans.to_char());
    let nb = if left {
        crate::ilaenv::ilaenv(1, name, &opts, m - 1, n, m - 1, -1)
    } else {
        crate::ilaenv::ilaenv(1, name, &opts, m, n - 1, n - 1, -1)
    };
    nw * nb
}

/// The workspace length `sormbr` performs best with.
#[must_use]
pub fn sormbr_work_size(vect: Vect, side: Side, trans: Trans, m: i32, n: i32) -> i32 {
    ormbr_size(vect, side, trans, m, n, "SORMQR", "SORMLQ")
}
/// The workspace length `dormbr` performs best with.
#[must_use]
pub fn dormbr_work_size(vect: Vect, side: Side, trans: Trans, m: i32, n: i32) -> i32 {
    ormbr_size(vect, side, trans, m, n, "DORMQR", "DORMLQ")
}
/// The workspace length `cunmbr` performs best with.
#[must_use]
pub fn cunmbr_work_size(vect: Vect, side: Side, trans: Trans, m: i32, n: i32) -> i32 {
    ormbr_size(vect, side, trans, m, n, "CUNMQR", "CUNMLQ")
}
/// The workspace length `zunmbr` performs best with.
#[must_use]
pub fn zunmbr_work_size(vect: Vect, side: Side, trans: Trans, m: i32, n: i32) -> i32 {
    ormbr_size(vect, side, trans, m, n, "ZUNMQR", "ZUNMLQ")
}
