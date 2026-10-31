//! Reduces a general matrix to bidiagonal form, unblocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gebd2` reduces a general `m` by `n` matrix `A` to upper or lower
//! bidiagonal form `B` by an orthogonal (unitary) transformation:
//! `Qᴴ * A * P = B`. If `m >= n`, `B` is upper bidiagonal; if `m < n`, lower
//! bidiagonal.
//!
//! # Arguments
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: `[in,out]` - the `m` by `n` matrix. On exit the diagonal and the
//!   first super-diagonal (`m >= n`) or sub-diagonal (`m < n`) hold `B`. The
//!   rest holds the reflectors: for `m >= n`, `Q`'s in the elements below the
//!   diagonal and `P`'s in the elements right of the first super-diagonal;
//!   for `m < n`, `Q`'s below the first sub-diagonal and `P`'s right of the
//!   diagonal. Each reflector has an implicit leading `1`.
//! - `lda`: Leading dimension of `A`, `>= max(1, m)`.
//! - `d`: The diagonal of `B`, dimension `min(m, n)` (out, real).
//! - `e`: The off-diagonal of `B`, dimension `min(m, n) - 1` (out, real).
//! - `tauq`, `taup`: The scalar factors of `Q`'s and `P`'s reflectors,
//!   dimension `min(m, n)` (out).
//! - `work`: Scratch, dimension `max(m, n)`.
//!
//! # Errors
//! Validates `m`, `n`, `lda`, matching the reference's `INFO < 0` checks.
//!
//! # Note
//! `Q = H(1) H(2) ... H(k)` and `P = G(1) G(2) ... G(k)` with
//! `H(i) = I - tauq*v*vᴴ` and `G(i) = I - taup*u*uᴴ`. Each step is one
//! [`crate::larfg`] to generate the reflector followed by one
//! [`crate::larf1f`] to apply it. The complex reference additionally
//! conjugates the row holding `u` around its `larfg`/`larf1f` pair
//! (`ZLACGV`) and applies `H(i)` with `conj(tauq)`; since
//! `Scalar::conjugate` is the identity on real types, one generic kernel
//! serves all four precisions and reduces to the real reference exactly. As
//! in [`crate::gelq2`], the reflector rows are gathered into compact buffers
//! rather than viewed through a stride of `lda`. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1f::{clarf1f, dlarf1f, larf1f_s, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larft_lvl2::{gather_strided, with_strided_slice_mut};
use crate::options::{Side, Trans};

pub(crate) type Larfg<T> = fn(i32, &mut T, &mut FortranArray<T>, i32, &mut T);
pub(crate) type Larf1f<T> = fn(
    Side,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! gebd2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $larfg:ident, $larf1f:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            tauq: &mut FortranArray<$t>,
            taup: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            gebd2(m, n, a, lda, d, e, tauq, taup, work, $larfg, $larf1f)
        }
    };
}

gebd2_wrapper!(
    /// Real Single Precision implementation of `gebd2`
    sgebd2,
    f32,
    f32,
    slarfg,
    slarf1f
);
gebd2_wrapper!(
    /// Real Double Precision implementation of `gebd2`
    dgebd2,
    f64,
    f64,
    dlarfg,
    dlarf1f
);
gebd2_wrapper!(
    /// Complex Single Precision implementation of `gebd2`
    cgebd2,
    num_core::complex::Complex<f32>,
    f32,
    clarfg,
    clarf1f
);
gebd2_wrapper!(
    /// Complex Double Precision implementation of `gebd2`
    zgebd2,
    num_core::complex::Complex<f64>,
    f64,
    zlarfg,
    zlarf1f
);

/// `larfg` on `count` elements spaced `stride` apart (0 elements is legal:
/// the reference passes a harmless address there and `larfg` with `n = 1`
/// never touches it).
pub(crate) fn larfg_strided<T: Number>(
    data: &mut [T],
    offset: usize,
    count: usize,
    stride: usize,
    n: i32,
    alpha: &mut T,
    tau: &mut T,
    larfg: Larfg<T>,
) -> Result<()> {
    if count == 0 {
        let mut dummy = FortranArray::new(&[T::zero()], &[1]);
        larfg(n, alpha, &mut dummy, 1, tau);
        Ok(())
    } else {
        with_strided_slice_mut(data, offset, count, stride, |x| {
            larfg(n, alpha, x, 1, tau);
            Ok(())
        })
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn gebd2<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    tauq: &mut FortranArray<T>,
    taup: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
    _larf1f: Larf1f<T>,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    }

    let mu = m.unsigned_abs() as usize;
    let nu = n.unsigned_abs() as usize;
    let ldau = lda.unsigned_abs() as usize;
    let idx = |row: usize, col: usize| col * ldau + row;
    let a_data = a.get_data_mut();
    let tq = tauq.get_data_mut();
    let tp = taup.get_data_mut();
    let dd = d.get_data_mut();
    let ee = e.get_data_mut();

    // Conjugates `len` entries of a row of A starting at (r, c), in place.
    let conj_row = |a_data: &mut [T], r: usize, c: usize, len: usize| {
        for k in 0..len {
            let p = idx(r, c) + k * ldau;
            a_data[p] = a_data[p].conjugate();
        }
    };
    // Applies a reflector (column vector at (vr, vc) of length `vlen`) from
    // the left, or a row vector, to the block C at (cr, cc), size mc x nc.
    let apply = |a_data: &mut [T],
                 work: &mut FortranArray<T>,
                 side: Side,
                 (vr, vc): (usize, usize),
                 vlen: usize,
                 tau: T,
                 (cr, cc): (usize, usize),
                 (mc, nc): (usize, usize)|
     -> Result<()> {
        let v = match side {
            Side::Left => gather_strided(a_data, idx(vr, vc), vlen, 1),
            Side::Right => gather_strided(a_data, idx(vr, vc), vlen, ldau),
        };
        let trans = if size_of::<T>() == size_of::<R>() {
            Trans::Transpose
        } else {
            Trans::ConjugateTranspose
        };
        larf1f_s(
            side,
            mc as i32,
            nc as i32,
            v.get_data(),
            0,
            1,
            tau,
            a_data,
            idx(cr, cc),
            lda,
            work.get_data_mut(),
            trans,
        )
    };

    if mu >= nu {
        // Reduce to upper bidiagonal form.
        for i in 0..nu {
            // Generate H(i) to annihilate A(i+1:m, i).
            let mut alpha = a_data[idx(i, i)];
            let mut tq_i = T::zero();
            larfg_strided(
                a_data,
                idx((i + 1).min(mu - 1), i),
                mu - i - 1,
                1,
                (mu - i) as i32,
                &mut alpha,
                &mut tq_i,
                larfg,
            )?;
            tq[i] = tq_i;
            dd[i] = alpha.real_part();

            if i + 1 < nu {
                // Apply H(i)ᴴ to A(i:m, i+1:n) from the left.
                apply(
                    a_data,
                    work,
                    Side::Left,
                    (i, i),
                    mu - i,
                    tq_i.conjugate(),
                    (i, i + 1),
                    (mu - i, nu - i - 1),
                )?;
            }
            a_data[idx(i, i)] = T::from_real(dd[i]);

            if i + 1 < nu {
                // Generate G(i) to annihilate A(i, i+2:n).
                let span = nu - i - 1;
                conj_row(a_data, i, i + 1, span);
                let mut alpha = a_data[idx(i, i + 1)];
                let mut tp_i = T::zero();
                larfg_strided(
                    a_data,
                    idx(i, (i + 2).min(nu - 1)),
                    span - 1,
                    ldau,
                    span as i32,
                    &mut alpha,
                    &mut tp_i,
                    larfg,
                )?;
                tp[i] = tp_i;
                ee[i] = alpha.real_part();

                // Apply G(i) to A(i+1:m, i+1:n) from the right.
                apply(
                    a_data,
                    work,
                    Side::Right,
                    (i, i + 1),
                    span,
                    tp_i,
                    (i + 1, i + 1),
                    (mu - i - 1, span),
                )?;
                conj_row(a_data, i, i + 1, span);
                a_data[idx(i, i + 1)] = T::from_real(ee[i]);
            } else {
                tp[i] = T::zero();
            }
        }
    } else {
        // Reduce to lower bidiagonal form.
        for i in 0..mu {
            // Generate G(i) to annihilate A(i, i+1:n).
            let span = nu - i;
            conj_row(a_data, i, i, span);
            let mut alpha = a_data[idx(i, i)];
            let mut tp_i = T::zero();
            larfg_strided(
                a_data,
                idx(i, (i + 1).min(nu - 1)),
                span - 1,
                ldau,
                span as i32,
                &mut alpha,
                &mut tp_i,
                larfg,
            )?;
            tp[i] = tp_i;
            dd[i] = alpha.real_part();

            if i + 1 < mu {
                // Apply G(i) to A(i+1:m, i:n) from the right.
                apply(
                    a_data,
                    work,
                    Side::Right,
                    (i, i),
                    span,
                    tp_i,
                    (i + 1, i),
                    (mu - i - 1, span),
                )?;
            }
            conj_row(a_data, i, i, span);
            a_data[idx(i, i)] = T::from_real(dd[i]);

            if i + 1 < mu {
                // Generate H(i) to annihilate A(i+2:m, i).
                let mut alpha = a_data[idx(i + 1, i)];
                let mut tq_i = T::zero();
                larfg_strided(
                    a_data,
                    idx((i + 2).min(mu - 1), i),
                    mu - i - 2,
                    1,
                    (mu - i - 1) as i32,
                    &mut alpha,
                    &mut tq_i,
                    larfg,
                )?;
                tq[i] = tq_i;
                ee[i] = alpha.real_part();

                // Apply H(i)ᴴ to A(i+1:m, i+1:n) from the left.
                apply(
                    a_data,
                    work,
                    Side::Left,
                    (i + 1, i),
                    mu - i - 1,
                    tq_i.conjugate(),
                    (i + 1, i + 1),
                    (mu - i - 1, nu - i - 1),
                )?;
                a_data[idx(i + 1, i)] = T::from_real(ee[i]);
            } else {
                tq[i] = T::zero();
            }
        }
    }
    Ok(())
}
