//! Computes the LQ factorization of a general matrix, unblocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gelq2` computes an LQ factorization of an `m` by `n` matrix `A`:
//!
//! ```text
//! A = (L 0) * Q
//! ```
//!
//! where `Q` is `n` by `n` orthogonal (unitary), `L` is `m` by `m` lower
//! triangular, and the `0` block is present only if `m < n`. `Q` is the
//! product of `k = min(m, n)` elementary reflectors, `Q = H(k) ... H(2) H(1)`,
//! each `H(i) = I - tau(i)*v(i)*v(i)^H` with `v(i)(1:i-1) = 0`, `v(i)(i) = 1`.
//!
//! # Arguments
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: The `m` by `n` matrix (mutable). On exit, the lower trapezoid holds
//!   `L`; the strict upper trapezoid, together with `tau`, holds `Q`'s
//!   reflectors (`v(i)`'s implicit leading `1` is not stored; its tail is
//!   `a[i, i+1..]`, along row `i` rather than down a column).
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: The reflectors' scalar factors, dimension `min(m, n)` (out).
//! - `work`: Scratch, dimension `m`.
//!
//! # Errors
//! Validates `m`, `n`, `lda`, matching the reference's `INFO < 0` checks.
//!
//! # Note
//! `geqr2`'s reflectors run down a column, so its `larfg`/`larf1f` calls use
//! `incx = incv = 1` (contiguous, matching `FortranArray`'s own column-major
//! layout directly). `gelq2`'s run *along a row* instead — `A(i, i:n)` in
//! column-major storage is `n - i + 1` elements each `lda` apart, not
//! adjacent — so the reference's own `larfg`/`larf1f` calls go through
//! `incx`/`incv = lda`. This port doesn't follow that literally, though:
//! copying the full contiguous span a strided access reaches (as
//! [`crate::larft_lvl2::view`] does, sized via `strided_len`) means copying
//! `O(stride)` elements to reach `O(count)` useful ones, and here `stride`
//! (`lda`) and `count` (up to `n`) are both `O(n)` — an `O(n²)`-per-iteration
//! copy that benchmarked an order of magnitude worse than every sibling in
//! this family before being caught. Instead, `x`/`v` are gathered into a
//! compact unit-stride buffer ([`crate::larft_lvl2::gather_strided`]/
//! [`crate::larft_lvl2::with_strided_slice_mut`]) and `larfg`/`larf1f` are
//! called with `incx`/`incv = 1` on that copy — mathematically the same
//! values, `O(n)` total to gather instead of `O(n²)`, and bit-identical
//! output, since neither routine's arithmetic depends on the memory stride
//! of its input, only the sequence of values it reads.
//!
//! The complex forms diverge more than a conjugated `tau` this time (the
//! pattern every other member of this family — `geqr2`, `org2r`/`ung2r`,
//! `orm2r`/`unm2r` — used): `ZGELQ2`/`CGELQ2` bracket *both* the `ZLARFG`
//! call and the `I < M` `ZLARF1F` call in `ZLACGV(N-I+1, A(I,I), LDA)`,
//! conjugating the whole reflector span (`alpha` and its tail together)
//! before generating `H(i)`, applying it with `TAU(I)` *un*conjugated while
//! the row is still in that conjugated state, then conjugating the span back
//! immediately after — `H = I - tau·v·vᴴ`'s conjugate landing on `v` here
//! instead of on `tau` the way `geqr2`'s `Side::Left` calls needed it, a
//! different but equally valid way to express the same reflector. Since
//! `Scalar::conjugate` is the identity for real types, conjugating
//! unconditionally (no real/complex branch) reduces to the real reference's
//! total absence of any such step, so one generic kernel still serves all
//! four precisions — it just conjugates the row in place directly against
//! `a_data`, rather than through the public `lacgv`, since there's no real
//! form of `lacgv` to inject a no-op version of (LAPACK never defines
//! `slacgv`/`dlacgv` at all — conjugating a real vector is a no-op the
//! reference doesn't even call out). This function is part of the LAPACK
//! library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larft_lvl2::{gather_strided, with_slice_mut2d, with_strided_slice_mut};
use crate::options::Side;

/// A precision-specific `larfg`.
type Larfg<T> = fn(i32, &mut T, &mut FortranArray<T>, i32, &mut T);
/// A precision-specific `larf1f`.
type Larf1f<T> = fn(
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

/// Real Single Precision implementation of `gelq2`
///
/// # Errors
///
/// See the module docs.
pub fn sgelq2(
    m: i32,
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &mut FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    gelq2(m, n, a, lda, tau, work, slarfg, slarf1f)
}

/// Real Double Precision implementation of `gelq2`
///
/// # Errors
///
/// See the module docs.
pub fn dgelq2(
    m: i32,
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &mut FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    gelq2(m, n, a, lda, tau, work, dlarfg, dlarf1f)
}

/// Complex Single Precision implementation of `gelq2`
///
/// # Errors
///
/// See the module docs.
pub fn cgelq2(
    m: i32,
    n: i32,
    a: &mut FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    tau: &mut FortranArray<num::complex::Complex<f32>>,
    work: &mut FortranArray<num::complex::Complex<f32>>,
) -> Result<()> {
    gelq2(m, n, a, lda, tau, work, clarfg, clarf1f)
}

/// Complex Double Precision implementation of `gelq2`
///
/// # Errors
///
/// See the module docs.
pub fn zgelq2(
    m: i32,
    n: i32,
    a: &mut FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    tau: &mut FortranArray<num::complex::Complex<f64>>,
    work: &mut FortranArray<num::complex::Complex<f64>>,
) -> Result<()> {
    gelq2(m, n, a, lda, tau, work, zlarfg, zlarf1f)
}

/// Generic kernel, shared by all four precisions.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn gelq2<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
    larf1f: Larf1f<T>,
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
    let k = mu.min(nu);
    let idx = |row: usize, col: usize| col * ldau + row;

    let a_data = a.get_data_mut();
    let tau_data = tau.get_data_mut();

    for i in 0..k {
        let span = nu - i; // N-I+1, the full row span (alpha + tail).

        // Conjugate A(i, i..n) in place -- a no-op for real T, since
        // `conjugate()` is the identity there.
        for c in 0..span {
            let a0 = idx(i, i) + c * ldau;
            a_data[a0] = a_data[a0].conjugate();
        }

        // Generate H(i) to annihilate A(i, i+1:n). `x`'s stride is `ldau`
        // (a row, not a column), so it's gathered into a compact buffer
        // (see `gather_strided`) rather than viewed with `lda` baked into a
        // wide, mostly-gap span -- `incx = 1` on the gathered copy, not
        // `lda`, matches.
        let mut alpha = a_data[idx(i, i)];
        let mut taui = T::zero();
        let xcount = nu - i - 1;
        with_strided_slice_mut(a_data, idx(i, i + 1), xcount, ldau, |x| {
            larfg(n - i as i32, &mut alpha, x, 1, &mut taui);
            Ok(())
        })?;
        a_data[idx(i, i)] = alpha;
        tau_data[i] = taui;

        if i + 1 < mu {
            // Apply H(i) to A(i+1:m, i:n) from the right, on the still-
            // conjugated row -- TAU(I) plain, not conjugated (the conjugate
            // this call needs lands on `v`, already applied above). `v`
            // (like `x` above) is gathered densely, `incv = 1`.
            let v = gather_strided(a_data, idx(i, i), span, ldau);
            let mi = (mu - i - 1) as i32;
            let ni = span as i32;
            let c_offset = idx(i + 1, i);
            let c_len = ldau * (span - 1) + (mu - i - 1);
            with_slice_mut2d(a_data, c_offset, c_len, ldau, |c| {
                larf1f(Side::Right, mi, ni, &v, 1, taui, c, lda, work)
            })?;
        }

        // Conjugate A(i, i..n) back.
        for c in 0..span {
            let a0 = idx(i, i) + c * ldau;
            a_data[a0] = a_data[a0].conjugate();
        }
    }

    Ok(())
}
