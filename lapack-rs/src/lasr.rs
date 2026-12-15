//! Applies a sequence of plane rotations to a general rectangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasr` applies a sequence of plane rotations to a real or complex matrix
//! `A`, from either the left or the right. With `P` the product of the
//! rotations, `A := P*A` when `side` is [`Side::Left`] and `A := A*Pᵀ` when it
//! is [`Side::Right`]. The rotations are real: `c(k)` and `s(k)` hold the
//! cosine and sine of the `k`-th rotation `R(k)`, and `P` is formed as
//! `R(z-1)*...*R(2)*R(1)` ([`Direct::Forward`]) or `R(1)*R(2)*...*R(z-1)`
//! ([`Direct::Backward`]), with `z = m` (left) or `n` (right).
//!
//! The plane each `R(k)` acts in depends on [`Pivot`]: `(k, k+1)` for
//! `Variable`, `(1, k+1)` for `Top`, `(k, z)` for `Bottom`.
//!
//! # Arguments
//! - `side`: Apply from the left or the right.
//! - `pivot`: The plane of each rotation.
//! - `direct`: Whether `P` is the forward or backward product.
//! - `m`, `n`: The dimensions of `A`.
//! - `c`, `s`: The cosines and sines, dimension `z - 1`.
//! - `a`: `[in,out]` - the matrix; on exit the transformed matrix.
//! - `lda`: The leading dimension of `A`, `>= max(1, m)`.
//!
//! # Errors
//! Returns [`LapackError`] for `m < 0` (argument 4), `n < 0` (5) or
//! `lda < max(1, m)` (9). The reference's `SIDE`, `PIVOT` and `DIRECT`
//! checks (1-3) cannot occur: those are enums here.
//!
//! # Note
//! A rotation with `c == 1` and `s == 0` is skipped exactly as in the
//! reference. All twelve loop nests are folded into one by describing each
//! rotation as a pair of lines (rows for `Left`, columns for `Right`) and the
//! order they are visited in; the arithmetic per element is unchanged. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Direct, Pivot, Side};

macro_rules! lasr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// This function validates its arguments.
        pub fn $name(side: Side,
    pivot: Pivot,
    direct: Direct,
    m: i32,
    n: i32,
    c: &impl AsMat<$r>,
    s: &impl AsMat<$r>,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
) -> Result<()> {
            lasr(side, pivot, direct, m, n, c, s, a, lda)
        }
    };
}

lasr_wrapper!(
    /// Real Single Precision implementation of lasr
    slasr,
    f32,
    f32
);
lasr_wrapper!(
    /// Real Double Precision implementation of lasr
    dlasr,
    f64,
    f64
);
lasr_wrapper!(
    /// Complex Single Precision implementation of lasr
    clasr,
    num_core::complex::Complex<f32>,
    f32
);
lasr_wrapper!(
    /// Complex Double Precision implementation of lasr
    zlasr,
    num_core::complex::Complex<f64>,
    f64
);

fn lasr<T, R>(
    side: Side,
    pivot: Pivot,
    direct: Direct,
    m: i32,
    n: i32,
    c: &impl AsMat<R>,
    s: &impl AsMat<R>,
    a: &mut impl AsMatMut<T>,
    lda: i32,
) -> Result<()>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let c = &c.as_mat();
    let s = &s.as_mat();
    if m < 0 {
        return Err(LapackError::invalid_argument(4, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            9,
            "LDA must be at least max(1, M)",
        ));
    }
    lasr_at(side, pivot, direct, m, n, |k| c[k], |k| s[k], a, 1, 1);
    Ok(())
}

/// Number of lines from which `SIDE = 'L'` goes down the columns. Below it the whole matrix is near at hand and the
/// reference's order, whose operations across a line are all independent, is the faster one.
const BY_COLUMNS: i32 = 96;

/// The rotation kernel, on the `m x n` block of `a` whose top-left corner is
/// `a(row0, col0)`, with the rotations supplied by `c_at`/`s_at` (1-based).
///
/// This is how the reference's callers pass a sub-block as `A(LL, 1)` and
/// slices of a work array as `C`/`S` - the public [`lasr`] validates and
/// calls it with a corner of `(1, 1)`.
#[allow(clippy::float_cmp)]
pub(crate) fn lasr_at<T, R>(
    side: Side,
    pivot: Pivot,
    direct: Direct,
    m: i32,
    n: i32,
    c_at: impl Fn(i32) -> R,
    s_at: impl Fn(i32) -> R,
    a: &mut impl AsMatMut<T>,
    row0: i32,
    col0: i32,
) where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let a = &mut a.as_mat_mut();
    let ld = a.ld();
    if m == 0 || n == 0 {
        return;
    }

    // `z` lines of length `len`; line `l`, position `i` lives at `at(l, i)`.
    let (z, len) = match side {
        Side::Left => (m, n),
        Side::Right => (n, m),
    };
    let at = move |l: i32, i: i32| match side {
        Side::Left => (row0 + l - 1, col0 + i - 1),
        Side::Right => (row0 + i - 1, col0 + l - 1),
    };

    // (p, q, k): rotation k acts on lines p and q, in forward order.
    let mut planes: Vec<(i32, i32, i32)> = match pivot {
        Pivot::Variable => (1..z).map(|j| (j, j + 1, j)).collect(),
        Pivot::Top => (2..=z).map(|j| (1, j, j - 1)).collect(),
        Pivot::Bottom => (1..z).map(|j| (j, z, j)).collect(),
    };
    if direct == Direct::Backward {
        planes.reverse();
    }

    let one = R::one();
    let zero = R::zero();
    if side == Side::Left && z >= BY_COLUMNS {
        // Lines are rows. A column takes all the rotations independently of the other columns, so each column is
        // walked in turn (contiguous memory) instead of each rotation across the columns: the same operations on every
        // element in the same order. Eight columns go side by side so that their chains of dependent operations
        // overlap. The formulas are the same for every pivot, with the line of the lower index first.
        let rotations: Vec<(usize, usize, T, T)> = planes
            .into_iter()
            .filter_map(|(p, q, k)| {
                let (ct, st) = (c_at(k), s_at(k));
                (!(ct == one && st == zero)).then(|| {
                    (
                        p.unsigned_abs() as usize - 1,
                        q.unsigned_abs() as usize - 1,
                        T::from_real(ct),
                        T::from_real(st),
                    )
                })
            })
            .collect();
        let base = (row0 - 1).unsigned_abs() as usize + (col0 - 1).unsigned_abs() as usize * ld;
        let data = &mut a.get_data_mut()[base..];
        let len = len.unsigned_abs() as usize;
        let mut j = 0;
        while j + 8 <= len {
            rotate_rows::<T, 8>(&mut data[j * ld..], ld, &rotations);
            j += 8;
        }
        while j < len {
            rotate_rows::<T, 1>(&mut data[j * ld..], ld, &rotations);
            j += 1;
        }
        return;
    }
    for (p, q, k) in planes {
        let (ct, st) = (c_at(k), s_at(k));
        if ct == one && st == zero {
            continue;
        }
        // Mixed-mode real*complex in the reference promotes the real
        // operand to complex, so these are full complex multiplies.
        let (cc, ss) = (T::from_real(ct), T::from_real(st));
        let ((r1, c1), (r2, c2)) = (at(p, 1), at(q, 1));
        let lin =
            |r: i32, c: i32| (r - 1).unsigned_abs() as usize + (c - 1).unsigned_abs() as usize * ld;
        let (ip, iq) = (lin(r1, c1), lin(r2, c2));
        let data = a.get_data_mut();
        let len = len.unsigned_abs() as usize;
        let rotate = |x: &mut T, y: &mut T| match pivot {
            Pivot::Variable | Pivot::Top => {
                let (xp, temp) = (*x, *y);
                *y = cc * temp - ss * xp;
                *x = ss * temp + cc * xp;
            }
            Pivot::Bottom => {
                let (temp, yq) = (*x, *y);
                *x = ss * yq + cc * temp;
                *y = cc * yq - ss * temp;
            }
        };
        if side == Side::Right {
            // Lines are contiguous columns, and `p < q` always: two disjoint slices.
            let (xs, ys) = (ip, iq);
            let (lo, hi) = data.split_at_mut(ys);
            for (x, y) in lo[xs..xs + len].iter_mut().zip(hi[..len].iter_mut()) {
                rotate(x, y);
            }
        } else {
            for k in 0..len {
                let (i1, i2) = (ip + k * ld, iq + k * ld);
                let (mut x, mut y) = (data[i1], data[i2]);
                rotate(&mut x, &mut y);
                data[i1] = x;
                data[i2] = y;
            }
        }
    }
}

/// The rotations, in turn, on `G` columns of `data`: `(x, y)` in lines `p` and `q` become `(s*y + c*x, c*y - s*x)`.
#[inline]
fn rotate_rows<T: Scalar + Number, const G: usize>(
    data: &mut [T],
    ld: usize,
    rotations: &[(usize, usize, T, T)],
) {
    for &(p, q, cc, ss) in rotations {
        for g in 0..G {
            let (ip, iq) = (g * ld + p, g * ld + q);
            let (x, y) = (data[ip], data[iq]);
            data[ip] = ss * y + cc * x;
            data[iq] = cc * y - ss * x;
        }
    }
}
