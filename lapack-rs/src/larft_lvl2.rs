//! Builds the triangular factor of a block reflector (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larft_lvl2` forms the `k` by `k` triangular factor `T` of a block
//! reflector `H`, which is defined as a product of `k` elementary reflectors:
//!
//! - `H = H(1) H(2) ... H(k)` if `direct = Forward`, giving `H = I - V*T*V^H`,
//! - `H = H(k) ... H(2) H(1)` if `direct = Backward`, giving `H = I - V*T^H*V^H`.
//!
//! `T` is upper triangular for `Forward`, lower triangular for `Backward`.
//! Each reflector `H(i)` is `I - tau(i)*v(i)*v(i)^H`; `storev` says whether
//! `v(i)` is stored as a column or a row of `V` (see the reference doxygen's
//! worked `n=5, k=3` diagram, reproduced in the reference source, for the
//! exact layout).
//!
//! This is the unblocked Level 2 BLAS version — the base case the recursive,
//! `ilaenv`-tuned `larft` calls once it has split its problem down far
//! enough. It's implemented (and useful) independently of `larft`, since it
//! has no dependency on `ilaenv`/`iparmq`.
//!
//! # Arguments
//! - `direct`: `Forward` or `Backward` (see above).
//! - `storev`: Whether each `v(i)` is a column or a row of `V`.
//! - `n`: The order of the block reflector `H`.
//! - `k`: The order of `T` — the number of elementary reflectors. `k >= 1`.
//! - `v`: The matrix holding the reflector vectors, `(ldv, k)` if
//!   `Columnwise`, `(ldv, n)` if `Rowwise`.
//! - `ldv`: Leading dimension of `V`.
//! - `tau`: `tau[i]` is `H(i)`'s scalar factor, dimension `k`.
//! - `t`: The `k` by `k` triangular factor (out).
//! - `ldt`: Leading dimension of `T`, `>= k`.
//!
//! # Errors
//! The reference has no `INFO` — this crate returns [`Result`](crate::error::Result)
//! only because it routes the algorithm's internal `*GEMV`/`*TRMV` steps
//! through the public, validated `gemv`/`trmv` (see the note below), and
//! forwarding whatever they report is strictly safer than a panic if this
//! routine's own offset/length arithmetic ever has a bug. For any valid
//! `n`/`k`/`ldv`/`ldt`, it always returns `Ok(())`.
//!
//! # Note
//! `T`'s already-built portion and the column/row of `T` being built are
//! always different columns of the same `T`, so — for the reason documented
//! on [`crate::getf2`] — the `*TRMV` self-application can't go through the
//! public, validated `trmv` on a `FortranArray::new`-wrapped sub-view without
//! losing the write; it's copied out, applied, and copied back instead (the
//! `*GEMV` calls read only from `V`, a genuinely separate array from the `T`
//! column they accumulate into, so they *can* just borrow an offset view of
//! `V`'s own backing data directly — no copy needed on that side, only on
//! `T`'s). `LASTV`/`PREVLASTV` reproduce the reference's exact
//! zero-trimming bookkeeping (skipping a reflector's already-known-zero
//! leading or trailing entries) rather than a simplified equivalent — the
//! `-0.0` traps this crate has already hit more than once make "should be
//! mathematically the same" not a safe substitute for "computes the same
//! sequence of operations as the reference." This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::trmv::{ctrmv, dtrmv, strmv, ztrmv};
use crate::error::Result;
use crate::options::{Diag, Direct, Storev, Trans, Uplo};

/// Real Single Precision implementation of `larft_lvl2`
///
/// # Errors
///
/// See the module docs.
pub fn slarft_lvl2(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v: &FortranArray<f32>,
    ldv: i32,
    tau: &FortranArray<f32>,
    t: &mut FortranArray<f32>,
    ldt: i32,
) -> Result<()> {
    larft_lvl2(
        direct,
        storev,
        n,
        k,
        v,
        ldv,
        tau,
        t,
        ldt,
        Trans::Transpose,
        false,
        sgemv,
        strmv,
        sgemm,
    )
}

/// Real Double Precision implementation of `larft_lvl2`
///
/// # Errors
///
/// See the module docs.
pub fn dlarft_lvl2(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v: &FortranArray<f64>,
    ldv: i32,
    tau: &FortranArray<f64>,
    t: &mut FortranArray<f64>,
    ldt: i32,
) -> Result<()> {
    larft_lvl2(
        direct,
        storev,
        n,
        k,
        v,
        ldv,
        tau,
        t,
        ldt,
        Trans::Transpose,
        false,
        dgemv,
        dtrmv,
        dgemm,
    )
}

/// Complex Single Precision implementation of `larft_lvl2`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn clarft_lvl2(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v: &FortranArray<num::complex::Complex<f32>>,
    ldv: i32,
    tau: &FortranArray<num::complex::Complex<f32>>,
    t: &mut FortranArray<num::complex::Complex<f32>>,
    ldt: i32,
) -> Result<()> {
    larft_lvl2(
        direct,
        storev,
        n,
        k,
        v,
        ldv,
        tau,
        t,
        ldt,
        Trans::ConjugateTranspose,
        true,
        cgemv,
        ctrmv,
        cgemm,
    )
}

/// Complex Double Precision implementation of `larft_lvl2`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zlarft_lvl2(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v: &FortranArray<num::complex::Complex<f64>>,
    ldv: i32,
    tau: &FortranArray<num::complex::Complex<f64>>,
    t: &mut FortranArray<num::complex::Complex<f64>>,
    ldt: i32,
) -> Result<()> {
    larft_lvl2(
        direct,
        storev,
        n,
        k,
        v,
        ldv,
        tau,
        t,
        ldt,
        Trans::ConjugateTranspose,
        true,
        zgemv,
        ztrmv,
        zgemm,
    )
}

/// A read-only offset view into `data`, starting at 0-based `offset` and
/// covering `len` elements — matched to exactly what the caller is about to
/// address (e.g. `(count - 1) * stride + 1` for a strided vector, via
/// [`strided_len`]) rather than "everything from `offset` to the end of
/// `data`": `V` can be tens of thousands of elements while any one reflector
/// only ever touches a handful of them, and `FortranArray::new` copies its
/// input, so an unbounded view here would turn every reflector into an
/// `O(n*k)` copy instead of the `O(n)` the algorithm actually needs.
///
/// `offset` (and the resulting end) are clamped to `data.len()` rather than
/// trusted outright: the reference computes addresses like `V(I+1, J)`
/// unconditionally (Fortran array arguments are just addresses), even when
/// `I+1` runs one past `N` for the last reflector of a square (`N == K`)
/// block — safe there only because the matching `M`/`N` GEMV dimension is
/// `0`, so the address is never dereferenced. Rust's `&data[offset..]` has no
/// such "compute but don't touch" allowance and panics outright on an
/// out-of-range `offset`, so it's clamped to an empty view instead.
pub(crate) fn view<T: Number>(data: &[T], offset: usize, len: usize) -> FortranArray<T> {
    let offset = offset.min(data.len());
    let end = (offset + len).min(data.len());
    FortranArray::new(&data[offset..end], &[end - offset])
}

/// The number of elements spanned by `count` entries spaced `stride` apart,
/// starting from the first — i.e. how much of the backing buffer a strided
/// vector access of `(count, stride)` actually reaches, for sizing [`view`].
#[allow(clippy::cast_sign_loss)]
pub(crate) const fn strided_len(count: i32, stride: usize) -> usize {
    if count <= 0 {
        0
    } else {
        (count as usize - 1) * stride + 1
    }
}

/// Gathers `count` elements from `data`, spaced `stride` apart starting at
/// 0-based `offset`, into a compact unit-stride buffer — unlike [`view`]
/// sized via [`strided_len`], which copies the *entire contiguous span* a
/// strided access reaches (`(count-1)*stride+1` elements), most of it gap
/// when `stride` is large relative to `count`. That's the right tool when
/// the caller keeps addressing the view with the original `lda`/`incx`
/// (`gemv`/`trmv`'s matrix arguments, whose own `(i, j)` indexing needs the
/// real stride baked into the shape) — but a routine that just wants the
/// `count` strided *values themselves* (`*LARFG`'s/`*LARF1F`'s row-oriented
/// `x`/`v`, e.g. in [`crate::gelq2`]) should gather them densely and pass
/// `incx = 1` to whatever reads the result, not `stride`: gathering turns an
/// `O(n)`-relevant access into an `O(n)` copy instead of `view`'s
/// `O(n*stride)` one, which is `O(n²)` when `stride` is itself `O(n)` — the
/// entire reason a naive port of `gelq2` (row-oriented, `incx = lda`
/// throughout) benchmarked an order of magnitude worse than every other
/// member of this family. Only call this with `count > 0`; the "offset one
/// past the end" tolerance `view`/`view2d` need doesn't apply here, since a
/// zero-count caller should skip gathering (and scattering) entirely rather
/// than reading `data[offset]` at all.
pub(crate) fn gather_strided<T: Number>(
    data: &[T],
    offset: usize,
    count: usize,
    stride: usize,
) -> FortranArray<T> {
    let buf: Vec<T> = (0..count).map(|c| data[offset + c * stride]).collect();
    FortranArray::new(&buf, &[count])
}

/// Applies `f` to a [`gather_strided`] copy of `count` elements spaced
/// `stride` apart starting at 0-based `offset`, scattering the (possibly
/// mutated) result back to those same strided positions afterward. Only
/// call this with `count > 0` (see [`gather_strided`]).
pub(crate) fn with_strided_slice_mut<T: Number>(
    data: &mut [T],
    offset: usize,
    count: usize,
    stride: usize,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let mut buf = gather_strided(data, offset, count, stride);
    f(&mut buf)?;
    for (c, &v) in buf.get_data().iter().enumerate() {
        data[offset + c * stride] = v;
    }
    Ok(())
}

/// A read-only offset view suitable for `gemv`/`trmv`'s matrix argument:
/// `FortranArray`'s `(i, j)` indexing (used internally by both) computes
/// offsets from the array's own declared `shape[0]`, not from the `lda` the
/// caller happens to pass alongside it, so that leading dimension must be
/// baked into the shape here to match. `cols` is the actual column count the
/// caller is about to address (see [`view`] for why that matters), not
/// however many more columns happen to fit in `data`. See [`view`] for why
/// `offset` is clamped rather than trusted.
#[allow(clippy::cast_sign_loss)]
pub(crate) fn view2d<T: Number>(
    data: &[T],
    offset: usize,
    lda: usize,
    cols: i32,
) -> FortranArray<T> {
    let offset = offset.min(data.len());
    let cols = cols.max(0) as usize;
    let end = (offset + lda * cols).min(data.len());
    FortranArray::new(&data[offset..end], &[lda, cols.max(1)])
}

/// Applies `f` to the length-`len` contiguous slice of `data` starting at
/// 0-based `offset`, through a copy (since `trmv`'s `x` and `gemv`'s `y` both
/// need to be `&mut FortranArray`, and `FortranArray::new` can only ever
/// copy), writing the result back afterward.
pub(crate) fn with_slice_mut<T: Number>(
    data: &mut [T],
    offset: usize,
    len: usize,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    // Clamped like `view`/`view2d`: a `len == 0` call can legitimately carry
    // an `offset` one past `data`'s end (the reference computes an address
    // like `A(I, MIN(I+1,N))` collapsing to a zero-length reference there,
    // but this crate's own index arithmetic doesn't replicate the `MIN`
    // clamp itself, only the "never dereference it" safety it protects).
    let offset = offset.min(data.len());
    let mut buf = FortranArray::new(&data[offset..][..len], &[len]);
    f(&mut buf)?;
    data[offset..][..len].copy_from_slice(buf.get_data());
    Ok(())
}

/// Applies `f` to the length-`len` contiguous slice of `data` starting at
/// 0-based `offset`, as a 2D `(ld, 1)`-shaped array — for `gemm`'s single-
/// column `C` argument, whose `(i, j)` indexing needs a declared shape (see
/// [`view2d`]) even though only the `j = 1` column is ever touched here.
pub(crate) fn with_slice_mut2d<T: Number>(
    data: &mut [T],
    offset: usize,
    len: usize,
    ld: usize,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    // See `with_slice_mut`'s clamp for why: a `len == 0` call can carry an
    // `offset` one past `data`'s end.
    let offset = offset.min(data.len());
    let mut buf = FortranArray::new(&data[offset..][..len], &[ld, 1]);
    f(&mut buf)?;
    data[offset..][..len].copy_from_slice(buf.get_data());
    Ok(())
}

type Gemv<T> = fn(
    Trans,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
type Trmv<T> =
    fn(Uplo, Trans, Diag, i32, &FortranArray<T>, i32, &mut FortranArray<T>, i32) -> Result<()>;
#[allow(clippy::type_complexity)]
type Gemm<T> = fn(
    Trans,
    Trans,
    i32,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

/// Generic kernel, shared by all four precisions.
///
/// The `usize -> i32` casts below are lossless: every length here is bounded
/// by `nu`/`ku`, which are `n.unsigned_abs()`/`k.unsigned_abs()` of the
/// original `i32` arguments.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
// In the reference `-TAU( I ) * V` is `-(TAU( I ) * V)` (unary minus binds
// looser than `*`), and a complex negation flips both components - so a zero
// part becomes `-0.0` - where `zero - tau` would give `+0.0`.
fn larft_lvl2<T: Scalar<Real = R> + Number, R: RealScalar>(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v: &FortranArray<T>,
    ldv: i32,
    tau: &FortranArray<T>,
    t: &mut FortranArray<T>,
    ldt: i32,
    trans: Trans,
    conjugate_rowwise: bool,
    gemv: Gemv<T>,
    trmv: Trmv<T>,
    gemm: Gemm<T>,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let zero = T::zero();
    let one = T::one();
    let nu = n.unsigned_abs() as usize;
    let ku = k.unsigned_abs() as usize;
    let ldvu = ldv.unsigned_abs() as usize;
    let ldtu = ldt.unsigned_abs() as usize;
    let v_data = v.get_data();
    let tau_data = tau.get_data();

    let vidx = |row: usize, col: usize| col * ldvu + row;
    let tidx = |row: usize, col: usize| col * ldtu + row;

    if direct == Direct::Forward {
        // ii is 0-based; the reference's 1-based I is ii + 1.
        let mut prevlastv = nu; // 1-based
        // The reference's `LASTV` is the variable of a `DO LASTV = N, I+1, -1`
        // search. A Fortran `DO` always assigns its variable the initial value
        // first, so even a zero-trip search (`I == N`) leaves `LASTV = N`
        // rather than whatever an earlier iteration found; every pass below
        // therefore assigns it afresh (verified against the reference with
        // zero-containing data, see `parity_*larft_with_zeros`).
        let mut lastv: usize; // 1-based
        for ii in 0..ku {
            let i1 = ii + 1; // 1-based I
            prevlastv = prevlastv.max(i1);
            if tau_data[ii] == zero {
                let t_data = t.get_data_mut();
                for jj in 0..i1 {
                    t_data[tidx(jj, ii)] = zero;
                }
                continue;
            }
            let taui = tau_data[ii];
            // Skip trailing zeros: search V's row/column N downto I+1. Only
            // reassign `lastv` when that range is nonempty (I < N) — a
            // nonzero-trip search always lands on a real value (found, or
            // the I sentinel if not found), matching the reference exactly.
            // A zero-trip Fortran `DO` still sets its variable to the loop's
            // initial value (here N), so `lastv` is reset on every pass.
            if i1 >= nu {
                lastv = nu;
            } else {
                lastv = i1; // 1-based sentinel, "none found"
                match storev {
                    Storev::Columnwise => {
                        for lv in (i1 + 1..=nu).rev() {
                            if v_data[vidx(lv - 1, ii)] != zero {
                                lastv = lv;
                                break;
                            }
                        }
                    }
                    Storev::Rowwise => {
                        for lv in (i1 + 1..=nu).rev() {
                            if v_data[vidx(ii, lv - 1)] != zero {
                                lastv = lv;
                                break;
                            }
                        }
                    }
                }
            }
            {
                let t_data = t.get_data_mut();
                match storev {
                    Storev::Columnwise => {
                        for jj in 0..ii {
                            t_data[tidx(jj, ii)] =
                                (taui * v_data[vidx(ii, jj)].conjugate()).scale_real(-R::one());
                        }
                    }
                    Storev::Rowwise => {
                        for jj in 0..ii {
                            t_data[tidx(jj, ii)] =
                                (taui * v_data[vidx(jj, ii)]).scale_real(-R::one());
                        }
                    }
                }
            }
            let jbound = lastv.min(prevlastv); // 1-based
            match storev {
                Storev::Columnwise => {
                    // T(1:i-1,i) += -tau(i) * V(i+1:j,1:i-1)^T * V(i+1:j,i)
                    let m = jbound as i32 - i1 as i32;
                    let a = view2d(v_data, vidx(ii + 1, 0), ldvu, ii as i32);
                    let x = view(v_data, vidx(ii + 1, ii), strided_len(m, 1));
                    with_slice_mut(t.get_data_mut(), tidx(0, ii), ii, |y| {
                        gemv(
                            trans,
                            m,
                            ii as i32,
                            taui.scale_real(-R::one()),
                            &a,
                            ldv,
                            &x,
                            1,
                            one,
                            y,
                            1,
                        )
                    })?;
                }
                Storev::Rowwise => {
                    // T(1:i-1,i) += -tau(i) * V(1:i-1,i+1:j) * V(i,i+1:j)^H
                    // (complex: `V`'s conjugate must land on the vector
                    // operand, which `gemv` can't express — only `gemm`'s
                    // `transb` can conjugate a non-`A` operand — so the
                    // reference itself switches to `*GEMM` there; real
                    // conjugation is a no-op, so the reference stays on
                    // `*GEMV`, matched here via `conjugate_rowwise`.)
                    let nn = jbound as i32 - i1 as i32;
                    let a = view2d(v_data, vidx(0, ii + 1), ldvu, nn);
                    if conjugate_rowwise {
                        let b = view2d(v_data, vidx(ii, ii + 1), ldvu, nn);
                        with_slice_mut2d(t.get_data_mut(), tidx(0, ii), ii, ldtu, |y| {
                            gemm(
                                Trans::NoTranspose,
                                Trans::ConjugateTranspose,
                                ii as i32,
                                1,
                                nn,
                                taui.scale_real(-R::one()),
                                &a,
                                ldv,
                                &b,
                                ldv,
                                one,
                                y,
                                ldt,
                            )
                        })?;
                    } else {
                        let x = view(v_data, vidx(ii, ii + 1), strided_len(nn, ldvu));
                        with_slice_mut(t.get_data_mut(), tidx(0, ii), ii, |y| {
                            gemv(
                                Trans::NoTranspose,
                                ii as i32,
                                nn,
                                taui.scale_real(-R::one()),
                                &a,
                                ldv,
                                &x,
                                ldv,
                                one,
                                y,
                                1,
                            )
                        })?;
                    }
                }
            }
            // T(1:i-1,i) := T(1:i-1,1:i-1) * T(1:i-1,i)
            let a = view2d(t.get_data(), tidx(0, 0), ldtu, ii as i32);
            with_slice_mut(t.get_data_mut(), tidx(0, ii), ii, |x| {
                trmv(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    ii as i32,
                    &a,
                    ldt,
                    x,
                    1,
                )
            })?;
            t.get_data_mut()[tidx(ii, ii)] = taui;
            prevlastv = if ii > 0 { prevlastv.max(lastv) } else { lastv };
        }
    } else {
        let mut prevlastv = 1usize; // 1-based
        // As in the Forward branch: the search is `DO LASTV = 1, I-1`, so a
        // zero-trip search (`I == 1`) still leaves `LASTV = 1`.
        let mut lastv: usize; // 1-based
        for ii in (0..ku).rev() {
            let i1 = ii + 1; // 1-based I
            if tau_data[ii] == zero {
                let t_data = t.get_data_mut();
                for jj in ii..ku {
                    t_data[tidx(jj, ii)] = zero;
                }
                continue;
            }
            let taui = tau_data[ii];
            if i1 < ku {
                // Skip leading zeros: search V's row/column 1 upto I-1. Only
                // reassign `lastv` when that range is nonempty (I > 1).
                // A zero-trip Fortran `DO` still sets its variable to the loop's
                // initial value (here 1), so `lastv` is reset on every pass.
                if i1 <= 1 {
                    lastv = 1;
                } else {
                    lastv = i1; // 1-based sentinel, "none found"
                    match storev {
                        Storev::Columnwise => {
                            for lv in 1..i1 {
                                if v_data[vidx(lv - 1, ii)] != zero {
                                    lastv = lv;
                                    break;
                                }
                            }
                        }
                        Storev::Rowwise => {
                            for lv in 1..i1 {
                                if v_data[vidx(ii, lv - 1)] != zero {
                                    lastv = lv;
                                    break;
                                }
                            }
                        }
                    }
                }
                let fixed0 = nu - ku + ii; // 0-based row/col for V(N-K+I, *) or V(*, N-K+I)
                {
                    let t_data = t.get_data_mut();
                    match storev {
                        Storev::Columnwise => {
                            for jj in (ii + 1)..ku {
                                t_data[tidx(jj, ii)] = (taui
                                    * v_data[vidx(fixed0, jj)].conjugate())
                                .scale_real(-R::one());
                            }
                        }
                        Storev::Rowwise => {
                            for jj in (ii + 1)..ku {
                                t_data[tidx(jj, ii)] =
                                    (taui * v_data[vidx(jj, fixed0)]).scale_real(-R::one());
                            }
                        }
                    }
                }
                let jbound = lastv.max(prevlastv); // 1-based
                let ylen = ku - i1;
                match storev {
                    Storev::Columnwise => {
                        // T(i+1:k,i) += -tau(i) * V(j:n-k+i,i+1:k)^T * V(j:n-k+i,i)
                        let m = nu as i32 - ku as i32 + i1 as i32 - jbound as i32;
                        let a = view2d(v_data, vidx(jbound - 1, ii + 1), ldvu, ylen as i32);
                        let x = view(v_data, vidx(jbound - 1, ii), strided_len(m, 1));
                        with_slice_mut(t.get_data_mut(), tidx(ii + 1, ii), ylen, |y| {
                            gemv(
                                trans,
                                m,
                                ylen as i32,
                                taui.scale_real(-R::one()),
                                &a,
                                ldv,
                                &x,
                                1,
                                one,
                                y,
                                1,
                            )
                        })?;
                    }
                    Storev::Rowwise => {
                        // T(i+1:k,i) += -tau(i) * V(i+1:k,j:n-k+i) * V(i,j:n-k+i)^H
                        // (see the Forward branch's Rowwise arm for why this
                        // is `*GEMM` for complex, `*GEMV` for real.)
                        let nn = nu as i32 - ku as i32 + i1 as i32 - jbound as i32;
                        let a = view2d(v_data, vidx(ii + 1, jbound - 1), ldvu, nn);
                        if conjugate_rowwise {
                            let b = view2d(v_data, vidx(ii, jbound - 1), ldvu, nn);
                            with_slice_mut2d(
                                t.get_data_mut(),
                                tidx(ii + 1, ii),
                                ylen,
                                ldtu,
                                |y| {
                                    gemm(
                                        Trans::NoTranspose,
                                        Trans::ConjugateTranspose,
                                        ylen as i32,
                                        1,
                                        nn,
                                        taui.scale_real(-R::one()),
                                        &a,
                                        ldv,
                                        &b,
                                        ldv,
                                        one,
                                        y,
                                        ldt,
                                    )
                                },
                            )?;
                        } else {
                            let x = view(v_data, vidx(ii, jbound - 1), strided_len(nn, ldvu));
                            with_slice_mut(t.get_data_mut(), tidx(ii + 1, ii), ylen, |y| {
                                gemv(
                                    Trans::NoTranspose,
                                    ylen as i32,
                                    nn,
                                    taui.scale_real(-R::one()),
                                    &a,
                                    ldv,
                                    &x,
                                    ldv,
                                    one,
                                    y,
                                    1,
                                )
                            })?;
                        }
                    }
                }
                // T(i+1:k,i) := T(i+1:k,i+1:k) * T(i+1:k,i)
                let a = view2d(t.get_data(), tidx(ii + 1, ii + 1), ldtu, ylen as i32);
                with_slice_mut(t.get_data_mut(), tidx(ii + 1, ii), ylen, |x| {
                    trmv(
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        ylen as i32,
                        &a,
                        ldt,
                        x,
                        1,
                    )
                })?;
                prevlastv = if i1 > 1 { prevlastv.min(lastv) } else { lastv };
            }
            t.get_data_mut()[tidx(ii, ii)] = taui;
        }
    }
    Ok(())
}
