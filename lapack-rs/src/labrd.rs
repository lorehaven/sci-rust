//! Reduces the first `nb` rows and columns of a general matrix to bidiagonal
//! form, returning the matrices needed to update the rest.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `labrd` reduces the first `nb` rows and columns of a real or complex
//! general `m` by `n` matrix `A` to upper or lower bidiagonal form by an
//! orthogonal (unitary) transformation `Qᴴ * A * P`, and returns the
//! matrices `X` and `Y` which are needed to apply the transformation to the
//! unreduced part of `A`. If `m >= n`, `A` is reduced to upper bidiagonal
//! form; if `m < n`, to lower bidiagonal form. It is the panel kernel of
//! [`crate::gebrd`].
//!
//! # Arguments
//! - `m`, `n`: The dimensions of `A`.
//! - `nb`: The number of leading rows and columns to reduce.
//! - `a`: `[in,out]` - the `m` by `n` matrix. On exit the first `nb` rows and
//!   columns hold the reduced bidiagonal part (diagonal and off-diagonal are
//!   returned separately in `d`/`e`) and the reflectors, as in
//!   [`crate::gebd2`].
//! - `lda`: Leading dimension of `A`, `>= max(1, m)`.
//! - `d`, `e`: The diagonal and off-diagonal of the reduced part, dimension
//!   `nb` (out, real).
//! - `tauq`, `taup`: The reflectors' scalar factors, dimension `nb` (out).
//! - `x`: The `m` by `nb` matrix `X` (out); `ldx >= max(1, m)`.
//! - `y`: The `n` by `nb` matrix `Y` (out); `ldy >= max(1, n)`.
//!
//! # Errors
//! Returns [`LapackError`] if `lda`, `ldx` or `ldy` are too small. (The
//! reference does not validate its arguments; these checks only keep the
//! index arithmetic in bounds.)
//!
//! # Note
//! The reference is one long run of Level 2 BLAS calls on sub-matrices
//! addressed as `A(I,I+1)`, `Y(I+1,1)`, and so on. This crate's BLAS takes
//! whole arrays, so [`gemv`] here is a small local routine over a slice, an
//! offset and a leading dimension that follows the reference `GEMV`'s loop
//! order exactly. A call's destination vector is copied out and back around
//! it, which also lets it live in the same buffer as the matrix operand
//! (e.g. `A(I,I)` updated from `A(I,1:I-1)`). The complex reference wraps
//! several calls in `ZLACGV`; conjugation is the identity on real types, so
//! one kernel serves all four precisions. The only real/complex difference
//! left is whether `A(I,I)` keeps the reflector's `beta` on exit when it is
//! the last column (real) or its previous value (complex), which is
//! overwritten by [`crate::gebrd`] anyway. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gebd2::{Larfg, larfg_strided};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};

macro_rules! labrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $larfg:ident, $beta:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32,
            n: i32,
            nb: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            tauq: &mut FortranArray<$t>,
            taup: &mut FortranArray<$t>,
            x: &mut FortranArray<$t>,
            ldx: i32,
            y: &mut FortranArray<$t>,
            ldy: i32,
        ) -> Result<()> {
            if lda < 1.max(m) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, M)"));
            }
            if ldx < 1.max(m) {
                return Err(LapackError::invalid_argument(11, "LDX must be at least max(1, M)"));
            }
            if ldy < 1.max(n) {
                return Err(LapackError::invalid_argument(13, "LDY must be at least max(1, N)"));
            }
            labrd(
                m, n, nb, a.get_data_mut(), 0, lda, d.get_data_mut(), e.get_data_mut(),
                tauq.get_data_mut(), taup.get_data_mut(), x.get_data_mut(), 0, ldx,
                y.get_data_mut(), 0, ldy, $larfg, $beta,
            )
        }
    };
}

labrd_wrapper!(
    /// Real Single Precision implementation of `labrd`
    slabrd,
    f32,
    f32,
    slarfg,
    true
);
labrd_wrapper!(
    /// Real Double Precision implementation of `labrd`
    dlabrd,
    f64,
    f64,
    dlarfg,
    true
);
labrd_wrapper!(
    /// Complex Single Precision implementation of `labrd`
    clabrd,
    num_core::complex::Complex<f32>,
    f32,
    clarfg,
    false
);
labrd_wrapper!(
    /// Complex Double Precision implementation of `labrd`
    zlabrd,
    num_core::complex::Complex<f64>,
    f64,
    zlarfg,
    false
);

/// Reference `GEMV` on slices: `y := alpha*op(A)*x + beta*y` where `A` is the
/// `m x n` block at 0-based `aoff` with leading dimension `lda`, and `op` is
/// the identity (`trans == false`) or the (conjugate) transpose. `x` and `y`
/// are dense vectors; same loop order, and the same early exits, as the
/// reference.
#[allow(clippy::float_cmp)]
pub(crate) fn gemv<T: Scalar + Number>(
    trans: bool,
    m: usize,
    n: usize,
    alpha: T,
    a: &[T],
    aoff: usize,
    lda: usize,
    x: &[T],
    beta: T,
    y: &mut [T],
) {
    let (zero, one) = (T::zero(), T::one());
    if m == 0 || n == 0 || (alpha == zero && beta == one) {
        return;
    }
    let leny = if trans { n } else { m };
    if beta != one {
        for v in &mut y[..leny] {
            *v = if beta == zero { zero } else { beta * *v };
        }
    }
    if alpha == zero {
        return;
    }
    if trans {
        for j in 0..n {
            let col = &a[aoff + j * lda..aoff + j * lda + m];
            let mut temp = zero;
            for i in 0..m {
                temp += col[i].conjugate() * x[i];
            }
            y[j] += alpha * temp;
        }
    } else {
        for j in 0..n {
            let temp = alpha * x[j];
            let col = &a[aoff + j * lda..aoff + j * lda + m];
            for i in 0..m {
                y[i] += temp * col[i];
            }
        }
    }
}

pub(crate) fn get<T: Copy>(data: &[T], off: usize, inc: usize, len: usize) -> Vec<T> {
    (0..len).map(|k| data[off + k * inc]).collect()
}

pub(crate) fn put<T: Copy>(data: &mut [T], off: usize, inc: usize, v: &[T]) {
    for (k, &x) in v.iter().enumerate() {
        data[off + k * inc] = x;
    }
}

pub(crate) fn conj<T: Scalar + Number>(data: &mut [T], off: usize, inc: usize, len: usize) {
    for k in 0..len {
        data[off + k * inc] = data[off + k * inc].conjugate();
    }
}

pub(crate) fn scal<T: Number>(data: &mut [T], off: usize, len: usize, alpha: T) {
    for v in &mut data[off..off + len] {
        *v *= alpha;
    }
}

/// The panel kernel shared with [`crate::gebrd`]: `a`, `x` and `y` are the
/// raw buffers with 0-based offsets `a0`, `x0`, `y0` of their `(1,1)`
/// element. `store_beta` selects the real reference's behaviour of leaving
/// the reflector's `beta` in the last diagonal slot.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn labrd<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    nb: i32,
    a: &mut [T],
    a0: usize,
    lda: i32,
    d: &mut [R],
    e: &mut [R],
    tauq: &mut [T],
    taup: &mut [T],
    x: &mut [T],
    x0: usize,
    ldx: i32,
    y: &mut [T],
    y0: usize,
    ldy: i32,
    larfg: Larfg<T>,
    store_beta: bool,
) -> Result<()> {
    if m <= 0 || n <= 0 {
        return Ok(());
    }
    let (m, n, nb) = (m as usize, n as usize, nb as usize);
    let (lda, ldx, ldy) = (lda as usize, ldx as usize, ldy as usize);
    let (zero, one) = (T::zero(), T::one());
    let mone = zero - one;
    // 1-based element offsets.
    let ao = |i: usize, j: usize| a0 + (j - 1) * lda + (i - 1);
    let xo = |i: usize, j: usize| x0 + (j - 1) * ldx + (i - 1);
    let yo = |i: usize, j: usize| y0 + (j - 1) * ldy + (i - 1);

    // `gemv!(trans, m, n, alpha, MATRIX, moff, mld, XBUF, xoff, xinc, beta,
    //        YBUF, yoff, yinc)` - gathers x and y, runs the reference loops,
    // and scatters y back. The buffers may alias the matrix buffer.
    macro_rules! gemv {
        ($tr:expr, $mm:expr, $nn:expr, $alpha:expr, $mat:ident, $moff:expr, $mld:expr,
         $xb:ident, $xoff:expr, $xinc:expr, $beta:expr, $yb:ident, $yoff:expr, $yinc:expr) => {{
            let (mm, nn) = ($mm, $nn);
            if mm > 0 && nn > 0 {
                let (lx, ly) = if $tr { (mm, nn) } else { (nn, mm) };
                let xv = get(&*$xb, $xoff, $xinc, lx);
                let mut yv = get(&*$yb, $yoff, $yinc, ly);
                gemv(
                    $tr, mm, nn, $alpha, &*$mat, $moff, $mld, &xv, $beta, &mut yv,
                );
                put($yb, $yoff, $yinc, &yv);
            }
        }};
    }

    if m >= n {
        // Reduce to upper bidiagonal form.
        for i in 1..=nb {
            // Update A(i:m,i).
            conj(y, yo(i, 1), ldy, i - 1);
            gemv!(
                false,
                m - i + 1,
                i - 1,
                mone,
                a,
                ao(i, 1),
                lda,
                y,
                yo(i, 1),
                ldy,
                one,
                a,
                ao(i, i),
                1
            );
            conj(y, yo(i, 1), ldy, i - 1);
            gemv!(
                false,
                m - i + 1,
                i - 1,
                mone,
                x,
                xo(i, 1),
                ldx,
                a,
                ao(1, i),
                1,
                one,
                a,
                ao(i, i),
                1
            );

            // Generate reflection Q(i) to annihilate A(i+1:m,i).
            let mut alpha = a[ao(i, i)];
            larfg_strided(
                a,
                ao((i + 1).min(m), i),
                m - i,
                1,
                (m - i + 1) as i32,
                &mut alpha,
                &mut tauq[i - 1],
                larfg,
            )?;
            d[i - 1] = alpha.real_part();
            if store_beta {
                a[ao(i, i)] = alpha;
            }
            if i < n {
                a[ao(i, i)] = one;

                // Compute Y(i+1:n,i).
                gemv!(
                    true,
                    m - i + 1,
                    n - i,
                    one,
                    a,
                    ao(i, i + 1),
                    lda,
                    a,
                    ao(i, i),
                    1,
                    zero,
                    y,
                    yo(i + 1, i),
                    1
                );
                gemv!(
                    true,
                    m - i + 1,
                    i - 1,
                    one,
                    a,
                    ao(i, 1),
                    lda,
                    a,
                    ao(i, i),
                    1,
                    zero,
                    y,
                    yo(1, i),
                    1
                );
                gemv!(
                    false,
                    n - i,
                    i - 1,
                    mone,
                    y,
                    yo(i + 1, 1),
                    ldy,
                    y,
                    yo(1, i),
                    1,
                    one,
                    y,
                    yo(i + 1, i),
                    1
                );
                gemv!(
                    true,
                    m - i + 1,
                    i - 1,
                    one,
                    x,
                    xo(i, 1),
                    ldx,
                    a,
                    ao(i, i),
                    1,
                    zero,
                    y,
                    yo(1, i),
                    1
                );
                gemv!(
                    true,
                    i - 1,
                    n - i,
                    mone,
                    a,
                    ao(1, i + 1),
                    lda,
                    y,
                    yo(1, i),
                    1,
                    one,
                    y,
                    yo(i + 1, i),
                    1
                );
                scal(y, yo(i + 1, i), n - i, tauq[i - 1]);

                // Update A(i,i+1:n).
                conj(a, ao(i, i + 1), lda, n - i);
                conj(a, ao(i, 1), lda, i);
                gemv!(
                    false,
                    n - i,
                    i,
                    mone,
                    y,
                    yo(i + 1, 1),
                    ldy,
                    a,
                    ao(i, 1),
                    lda,
                    one,
                    a,
                    ao(i, i + 1),
                    lda
                );
                conj(a, ao(i, 1), lda, i);
                conj(x, xo(i, 1), ldx, i - 1);
                gemv!(
                    true,
                    i - 1,
                    n - i,
                    mone,
                    a,
                    ao(1, i + 1),
                    lda,
                    x,
                    xo(i, 1),
                    ldx,
                    one,
                    a,
                    ao(i, i + 1),
                    lda
                );
                conj(x, xo(i, 1), ldx, i - 1);

                // Generate reflection P(i) to annihilate A(i,i+2:n).
                let mut alpha = a[ao(i, i + 1)];
                larfg_strided(
                    a,
                    ao(i, (i + 2).min(n)),
                    n - i - 1,
                    lda,
                    (n - i) as i32,
                    &mut alpha,
                    &mut taup[i - 1],
                    larfg,
                )?;
                e[i - 1] = alpha.real_part();
                a[ao(i, i + 1)] = one;

                // Compute X(i+1:m,i).
                gemv!(
                    false,
                    m - i,
                    n - i,
                    one,
                    a,
                    ao(i + 1, i + 1),
                    lda,
                    a,
                    ao(i, i + 1),
                    lda,
                    zero,
                    x,
                    xo(i + 1, i),
                    1
                );
                gemv!(
                    true,
                    n - i,
                    i,
                    one,
                    y,
                    yo(i + 1, 1),
                    ldy,
                    a,
                    ao(i, i + 1),
                    lda,
                    zero,
                    x,
                    xo(1, i),
                    1
                );
                gemv!(
                    false,
                    m - i,
                    i,
                    mone,
                    a,
                    ao(i + 1, 1),
                    lda,
                    x,
                    xo(1, i),
                    1,
                    one,
                    x,
                    xo(i + 1, i),
                    1
                );
                gemv!(
                    false,
                    i - 1,
                    n - i,
                    one,
                    a,
                    ao(1, i + 1),
                    lda,
                    a,
                    ao(i, i + 1),
                    lda,
                    zero,
                    x,
                    xo(1, i),
                    1
                );
                gemv!(
                    false,
                    m - i,
                    i - 1,
                    mone,
                    x,
                    xo(i + 1, 1),
                    ldx,
                    x,
                    xo(1, i),
                    1,
                    one,
                    x,
                    xo(i + 1, i),
                    1
                );
                scal(x, xo(i + 1, i), m - i, taup[i - 1]);
                conj(a, ao(i, i + 1), lda, n - i);
            }
        }
    } else {
        // Reduce to lower bidiagonal form.
        for i in 1..=nb {
            // Update A(i,i:n).
            conj(a, ao(i, i), lda, n - i + 1);
            conj(a, ao(i, 1), lda, i - 1);
            gemv!(
                false,
                n - i + 1,
                i - 1,
                mone,
                y,
                yo(i, 1),
                ldy,
                a,
                ao(i, 1),
                lda,
                one,
                a,
                ao(i, i),
                lda
            );
            conj(a, ao(i, 1), lda, i - 1);
            conj(x, xo(i, 1), ldx, i - 1);
            gemv!(
                true,
                i - 1,
                n - i + 1,
                mone,
                a,
                ao(1, i),
                lda,
                x,
                xo(i, 1),
                ldx,
                one,
                a,
                ao(i, i),
                lda
            );
            conj(x, xo(i, 1), ldx, i - 1);

            // Generate reflection P(i) to annihilate A(i,i+1:n).
            let mut alpha = a[ao(i, i)];
            larfg_strided(
                a,
                ao(i, (i + 1).min(n)),
                n - i,
                lda,
                (n - i + 1) as i32,
                &mut alpha,
                &mut taup[i - 1],
                larfg,
            )?;
            d[i - 1] = alpha.real_part();
            if store_beta {
                a[ao(i, i)] = alpha;
            }
            if i < m {
                a[ao(i, i)] = one;

                // Compute X(i+1:m,i).
                gemv!(
                    false,
                    m - i,
                    n - i + 1,
                    one,
                    a,
                    ao(i + 1, i),
                    lda,
                    a,
                    ao(i, i),
                    lda,
                    zero,
                    x,
                    xo(i + 1, i),
                    1
                );
                gemv!(
                    true,
                    n - i + 1,
                    i - 1,
                    one,
                    y,
                    yo(i, 1),
                    ldy,
                    a,
                    ao(i, i),
                    lda,
                    zero,
                    x,
                    xo(1, i),
                    1
                );
                gemv!(
                    false,
                    m - i,
                    i - 1,
                    mone,
                    a,
                    ao(i + 1, 1),
                    lda,
                    x,
                    xo(1, i),
                    1,
                    one,
                    x,
                    xo(i + 1, i),
                    1
                );
                gemv!(
                    false,
                    i - 1,
                    n - i + 1,
                    one,
                    a,
                    ao(1, i),
                    lda,
                    a,
                    ao(i, i),
                    lda,
                    zero,
                    x,
                    xo(1, i),
                    1
                );
                gemv!(
                    false,
                    m - i,
                    i - 1,
                    mone,
                    x,
                    xo(i + 1, 1),
                    ldx,
                    x,
                    xo(1, i),
                    1,
                    one,
                    x,
                    xo(i + 1, i),
                    1
                );
                scal(x, xo(i + 1, i), m - i, taup[i - 1]);

                // Update A(i+1:m,i).
                conj(a, ao(i, i), lda, n - i + 1);
                conj(y, yo(i, 1), ldy, i - 1);
                gemv!(
                    false,
                    m - i,
                    i - 1,
                    mone,
                    a,
                    ao(i + 1, 1),
                    lda,
                    y,
                    yo(i, 1),
                    ldy,
                    one,
                    a,
                    ao(i + 1, i),
                    1
                );
                conj(y, yo(i, 1), ldy, i - 1);
                gemv!(
                    false,
                    m - i,
                    i,
                    mone,
                    x,
                    xo(i + 1, 1),
                    ldx,
                    a,
                    ao(1, i),
                    1,
                    one,
                    a,
                    ao(i + 1, i),
                    1
                );

                // Generate reflection Q(i) to annihilate A(i+2:m,i).
                let mut alpha = a[ao(i + 1, i)];
                larfg_strided(
                    a,
                    ao((i + 2).min(m), i),
                    m - i - 1,
                    1,
                    (m - i) as i32,
                    &mut alpha,
                    &mut tauq[i - 1],
                    larfg,
                )?;
                e[i - 1] = alpha.real_part();
                a[ao(i + 1, i)] = one;

                // Compute Y(i+1:n,i).
                gemv!(
                    true,
                    m - i,
                    n - i,
                    one,
                    a,
                    ao(i + 1, i + 1),
                    lda,
                    a,
                    ao(i + 1, i),
                    1,
                    zero,
                    y,
                    yo(i + 1, i),
                    1
                );
                gemv!(
                    true,
                    m - i,
                    i - 1,
                    one,
                    a,
                    ao(i + 1, 1),
                    lda,
                    a,
                    ao(i + 1, i),
                    1,
                    zero,
                    y,
                    yo(1, i),
                    1
                );
                gemv!(
                    false,
                    n - i,
                    i - 1,
                    mone,
                    y,
                    yo(i + 1, 1),
                    ldy,
                    y,
                    yo(1, i),
                    1,
                    one,
                    y,
                    yo(i + 1, i),
                    1
                );
                gemv!(
                    true,
                    m - i,
                    i,
                    one,
                    x,
                    xo(i + 1, 1),
                    ldx,
                    a,
                    ao(i + 1, i),
                    1,
                    zero,
                    y,
                    yo(1, i),
                    1
                );
                gemv!(
                    true,
                    i,
                    n - i,
                    mone,
                    a,
                    ao(1, i + 1),
                    lda,
                    y,
                    yo(1, i),
                    1,
                    one,
                    y,
                    yo(i + 1, i),
                    1
                );
                scal(y, yo(i + 1, i), n - i, tauq[i - 1]);
            } else {
                conj(a, ao(i, i), lda, n - i + 1);
            }
        }
    }
    Ok(())
}
