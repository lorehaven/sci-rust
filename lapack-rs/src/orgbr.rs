//! Generates the orthogonal/unitary matrices `Q` or `Pᴴ` determined by
//! [`crate::gebrd`].
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orgbr` generates one of the matrices `Q` or `Pᴴ` determined by `gebrd`
//! when reducing a matrix `A` to bidiagonal form: `A = Q * B * Pᴴ`. `Q` and
//! `Pᴴ` are defined as products of elementary reflectors `H(i)` or `G(i)`
//! respectively.
//!
//! If `vect` is [`Vect::Q`], `A` is assumed to have been an `nq` by `k`
//! matrix (`nq = m`) and `Q` is of order `m`: if `m >= k`, `Q` is the first
//! `n` columns of `H(1)...H(k)` (via [`crate::orgqr`]); if `m < k`,
//! `Q = H(1)...H(m-1)` is `m` by `m` with its first row and column those of
//! the identity.
//!
//! If `vect` is [`Vect::P`], `A` is assumed to have been a `k` by `nq`
//! matrix (`nq = n`) and `Pᴴ` is of order `n`: if `k < n`, `Pᴴ` is the first
//! `m` rows of `G(k)...G(1)` (via [`crate::orglq`]); if `k >= n`,
//! `Pᴴ = G(n-1)...G(1)` is `n` by `n` with its first row and column those of
//! the identity.
//!
//! The real forms are `*ORGBR`; the complex forms are `*UNGBR` (so this
//! crate exports `sorgbr`, `dorgbr`, `cungbr`, `zungbr`).
//!
//! # Arguments
//! - `vect`: Generate `Q` or `Pᴴ`.
//! - `m`, `n`: The rows and columns of the matrix to be returned. `m >= 0`;
//!   for `Q`, `n` is in `min(m, k)..=m`; for `Pᴴ`, `m` is in `min(n, k)..=n`.
//! - `k`: For `Q`, the number of columns of the original matrix; for `Pᴴ`,
//!   the number of rows of the original matrix.
//! - `a`: `[in,out]` - the vectors that define the reflectors, as returned by
//!   `gebrd`; on exit the `m` by `n` matrix `Q` or `Pᴴ`.
//! - `lda`: Leading dimension of `A`, `>= max(1, m)`.
//! - `tau`: The scalar factors of the reflectors (`tauq` or `taup`).
//! - `work`: Scratch; its length drives the blocking of the inner
//!   [`crate::orgqr`]/[`crate::orglq`] exactly as the reference's `LWORK`
//!   does. `max(1, min(m, n))` is the minimum, and
//!   [`dorgbr_work_size`] and friends report the best size.
//!
//! # Errors
//! Validates `m` (2), `n` (3), `k` (4) and `lda` (6) in the reference's
//! order. The reference's `VECT` check (1) cannot occur.
//!
//! # Note
//! When the shifted form is needed (`m < k` for `Q`, `k >= n` for `Pᴴ`) the
//! reflector vectors are first shifted one column right (or one row down) so
//! the identity border can be inserted, and the inner generator then works
//! on the trailing `(m-1) x (m-1)` (or `(n-1) x (n-1)`) block. That block is
//! `A(2,2)` in the reference, passed by address; this crate's generators
//! take whole arrays, so it is copied to a compact buffer, generated, and
//! copied back. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::set_work1;
use crate::options::Vect;
use crate::orglq::{
    cunglq, cunglq_work_size, dorglq, dorglq_work_size, sorglq, sorglq_work_size, zunglq,
    zunglq_work_size,
};
use crate::orgqr::{
    cungqr, cungqr_work_size, dorgqr, dorgqr_work_size, sorgqr, sorgqr_work_size, zungqr,
    zungqr_work_size,
};

type Gen<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;
type WorkSize = fn(i32, i32, i32) -> i32;

macro_rules! orgbr_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $qr:ident, $lq:ident, $qrs:ident, $lqs:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            vect: Vect,
            m: i32,
            n: i32,
            k: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            orgbr(vect, m, n, k, a, lda, tau, work, $qr, $lq)?;
            // WORK(1) = LWKOPT (1 for an empty matrix)
            let lwkopt = if m == 0 || n == 0 {
                1
            } else {
                work_size(vect, m, n, k, $qrs, $lqs)
            };
            set_work1(work, lwkopt);
            Ok(())
        }

        /// The workspace length this routine performs best with.
        #[must_use]
        pub fn $size(vect: Vect, m: i32, n: i32, k: i32) -> i32 {
            work_size(vect, m, n, k, $qrs, $lqs)
        }
    };
}

orgbr_wrapper!(
    /// Real Single Precision implementation of `orgbr`
    sorgbr,
    sorgbr_work_size,
    f32,
    sorgqr,
    sorglq,
    sorgqr_work_size,
    sorglq_work_size
);
orgbr_wrapper!(
    /// Real Double Precision implementation of `orgbr`
    dorgbr,
    dorgbr_work_size,
    f64,
    dorgqr,
    dorglq,
    dorgqr_work_size,
    dorglq_work_size
);
orgbr_wrapper!(
    /// Complex Single Precision implementation of `ungbr`
    cungbr,
    cungbr_work_size,
    num_core::complex::Complex<f32>,
    cungqr,
    cunglq,
    cungqr_work_size,
    cunglq_work_size
);
orgbr_wrapper!(
    /// Complex Double Precision implementation of `ungbr`
    zungbr,
    zungbr_work_size,
    num_core::complex::Complex<f64>,
    zungqr,
    zunglq,
    zungqr_work_size,
    zunglq_work_size
);

fn work_size(vect: Vect, m: i32, n: i32, k: i32, qrs: WorkSize, lqs: WorkSize) -> i32 {
    let mn = m.min(n);
    let inner = match vect {
        Vect::Q if m >= k => qrs(m, n, k),
        Vect::Q if m > 1 => qrs(m - 1, m - 1, m - 1),
        Vect::P if k < n => lqs(m, n, k),
        Vect::P if n > 1 => lqs(n - 1, n - 1, n - 1),
        _ => 1,
    };
    inner.max(mn).max(1)
}

/// Copies the `rows x cols` block of `a` at 0-based `(r0, c0)` into a compact
/// buffer, runs `f` on it, and copies it back.
#[allow(clippy::cast_sign_loss)]
fn with_block<T: Number>(
    a: &mut FortranArray<T>,
    lda: i32,
    (r0, c0): (i32, i32),
    (rows, cols): (i32, i32),
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let (ldau, r0, c0, rows, cols) = (
        lda as usize,
        r0 as usize,
        c0 as usize,
        rows as usize,
        cols as usize,
    );
    let data = a.get_data_mut();
    let mut buf = Vec::with_capacity(rows * cols);
    for j in 0..cols {
        for i in 0..rows {
            buf.push(data[(c0 + j) * ldau + r0 + i]);
        }
    }
    let mut blk = FortranArray::new(&buf, &[rows, cols]);
    f(&mut blk)?;
    let out = blk.get_data();
    for j in 0..cols {
        for i in 0..rows {
            data[(c0 + j) * ldau + r0 + i] = out[j * rows + i];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn orgbr<T: Scalar<Real = R> + Number, R: RealScalar>(
    vect: Vect,
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    orgqr: Gen<T>,
    orglq: Gen<T>,
) -> Result<()> {
    let wantq = vect == Vect::Q;
    if m < 0 {
        return Err(LapackError::invalid_argument(2, "M must be non-negative"));
    }
    if n < 0 || (wantq && (n > m || n < m.min(k))) || (!wantq && (m > n || m < n.min(k))) {
        return Err(LapackError::invalid_argument(
            3,
            "N out of range for the requested matrix",
        ));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(4, "K must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, M)",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }

    let zero = T::zero();
    let one = T::one();
    if wantq {
        // Form Q, determined by a call to gebrd to reduce an m-by-k matrix.
        if m >= k {
            orgqr(m, n, k, a, lda, tau, work)?;
        } else {
            // Shift the vectors which define the elementary reflectors one
            // column to the right, and set the first row and column of Q to
            // those of the unit matrix.
            for j in (2..=m).rev() {
                a[(1, j)] = zero;
                for i in (j + 1)..=m {
                    a[(i, j)] = a[(i, j - 1)];
                }
            }
            a[(1, 1)] = one;
            for i in 2..=m {
                a[(i, 1)] = zero;
            }
            if m > 1 {
                // Form Q(2:m,2:m).
                with_block(a, lda, (1, 1), (m - 1, m - 1), |blk| {
                    orgqr(m - 1, m - 1, m - 1, blk, m - 1, tau, work)
                })?;
            }
        }
    } else if k < n {
        // Form Pᴴ, determined by a call to gebrd to reduce a k-by-n matrix.
        orglq(m, n, k, a, lda, tau, work)?;
    } else {
        // Shift the vectors which define the elementary reflectors one row
        // downward, and set the first row and column of Pᴴ to those of the
        // unit matrix.
        a[(1, 1)] = one;
        for i in 2..=n {
            a[(i, 1)] = zero;
        }
        for j in 2..=n {
            for i in (2..j).rev() {
                a[(i, j)] = a[(i - 1, j)];
            }
            a[(1, j)] = zero;
        }
        if n > 1 {
            // Form Pᴴ(2:n,2:n).
            with_block(a, lda, (1, 1), (n - 1, n - 1), |blk| {
                orglq(n - 1, n - 1, n - 1, blk, n - 1, tau, work)
            })?;
        }
    }
    Ok(())
}
