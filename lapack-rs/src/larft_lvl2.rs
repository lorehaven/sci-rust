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
use crate::error::{LapackError, Result};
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

/// Validates the `DIRECT`/`STOREV` pair the way the reference does, giving the
/// 1-based position of the offending argument.
pub(crate) fn check_larft_flags(direct: Direct, storev: Storev) -> Result<()> {
    if direct == Direct::Backward && storev == Storev::Transposed {
        return Err(LapackError::invalid_argument(
            2,
            "STOREV 'T' needs DIRECT 'F'",
        ));
    } else if direct == Direct::Transposed && storev != Storev::Rowwise {
        return Err(LapackError::invalid_argument(
            1,
            "DIRECT 'T' needs STOREV 'R'",
        ));
    }
    Ok(())
}

/// Generic kernel, shared by all four precisions.
///
/// Works on a private copy of `T` (written back at the end) so the `TRMV`
/// self-application and every strided update can go through the validated
/// BLAS entry points against plain dense copies. Real types take the `GEMV`
/// path wherever the reference does and complex types its `GEMM` one;
/// `complex` selects between them.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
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
    complex: bool,
    gemv: Gemv<T>,
    trmv: Trmv<T>,
    gemm: Gemm<T>,
) -> Result<()> {
    check_larft_flags(direct, storev)?;
    if n == 0 || k == 0 {
        return Ok(());
    }
    let (dirf, dirb, dirt) = (
        direct == Direct::Forward,
        direct == Direct::Backward,
        direct == Direct::Transposed,
    );
    let (storec, storer, storet) = (
        storev == Storev::Columnwise,
        storev == Storev::Rowwise,
        storev == Storev::Transposed,
    );
    let (qr, lqt, lq, ql, rqt, rq) = (
        dirf && storec,
        dirf && storet,
        dirf && storer,
        dirb && storec,
        dirt && storer,
        dirb && storer,
    );
    let (nu, ku) = (n.unsigned_abs() as usize, k.unsigned_abs() as usize);
    let (ldvu, ldtu) = (ldv.unsigned_abs() as usize, ldt.unsigned_abs() as usize);
    let vd = v.get_data();
    let taud = tau.get_data();
    let neg = |x: T| x.scale_real(-R::one());
    let one = T::one();
    let vix = |row: usize, col: usize| col * ldvu + row;
    let tix = |row: usize, col: usize| col * ldtu + row;
    let mut tb: Vec<T> = t.get_data().to_vec();

    if nu == 1 || ku == 1 {
        tb[0] = if lqt || rqt {
            taud[0].conjugate()
        } else {
            taud[0]
        };
        t.get_data_mut().copy_from_slice(&tb);
        return Ok(());
    }

    // y := alpha*A*x + y style update of a strided run of T through a dense copy.
    // `a_off`/`b_off` address V; `y_off`/`y_stride` address T.
    let upd = |tb: &mut Vec<T>,
               ycount: usize,
               y_off: usize,
               y_stride: usize,
               f: &dyn Fn(&mut FortranArray<T>) -> Result<()>|
     -> Result<()> {
        if ycount == 0 {
            return Ok(());
        }
        with_strided_slice_mut(tb, y_off, ycount, y_stride, f)
    };
    // The triangular self-application on a dense copy of the T block.
    let tri = |tb: &mut Vec<T>,
               uplo: Uplo,
               tr: Trans,
               cnt: usize,
               a_off: usize,
               x_off: usize,
               x_stride: usize|
     -> Result<()> {
        if cnt == 0 {
            return Ok(());
        }
        let snap = tb.clone();
        let a = view2d(&snap, a_off, ldtu, cnt as i32);
        with_strided_slice_mut(tb, x_off, cnt, x_stride, |x: &mut FortranArray<T>| {
            trmv(uplo, tr, Diag::NonUnit, cnt as i32, &a, ldt, x, 1)
        })
    };

    if qr {
        tb[0] = taud[0];
        for ii in 1..ku {
            let m = (nu - 1 - ii) as i32; // N - I
            for jj in 0..ii {
                tb[tix(jj, ii)] = neg(taud[ii] * vd[vix(ii, jj)].conjugate());
            }
            if m > 0 {
                let a = view2d(vd, vix(ii + 1, 0), ldvu, ii as i32);
                let x = view(vd, vix(ii + 1, ii), strided_len(m, 1));
                let alpha = neg(taud[ii]);
                upd(&mut tb, ii, tix(0, ii), 1, &|y| {
                    gemv(trans, m, ii as i32, alpha, &a, ldv, &x, 1, one, y, 1)
                })?;
            }
            tri(
                &mut tb,
                Uplo::Upper,
                Trans::NoTranspose,
                ii,
                0,
                tix(0, ii),
                1,
            )?;
            tb[tix(ii, ii)] = taud[ii];
        }
    } else if lq {
        tb[0] = taud[0];
        for ii in 1..ku {
            let m = (nu - 1 - ii) as i32; // N - I
            for jj in 0..ii {
                tb[tix(jj, ii)] = neg(taud[ii] * vd[vix(jj, ii)]);
            }
            if m > 0 {
                let a = view2d(vd, vix(0, ii + 1), ldvu, m);
                let alpha = neg(taud[ii]);
                if complex {
                    let b = view2d(vd, vix(ii, ii + 1), ldvu, m);
                    let mut cbuf: Vec<T> = (0..ii).map(|jj| tb[tix(jj, ii)]).collect();
                    let mut c = FortranArray::new(&cbuf, &[ii, 1]);
                    gemm(
                        Trans::NoTranspose,
                        Trans::ConjugateTranspose,
                        ii as i32,
                        1,
                        m,
                        alpha,
                        &a,
                        ldv,
                        &b,
                        ldv,
                        one,
                        &mut c,
                        ii as i32,
                    )?;
                    cbuf.copy_from_slice(c.get_data());
                    for (jj, &val) in cbuf.iter().enumerate() {
                        tb[tix(jj, ii)] = val;
                    }
                } else {
                    let x = view(vd, vix(ii, ii + 1), strided_len(m, ldvu));
                    upd(&mut tb, ii, tix(0, ii), 1, &|y| {
                        gemv(
                            Trans::NoTranspose,
                            ii as i32,
                            m,
                            alpha,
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
            tri(
                &mut tb,
                Uplo::Upper,
                Trans::NoTranspose,
                ii,
                0,
                tix(0, ii),
                1,
            )?;
            tb[tix(ii, ii)] = taud[ii];
        }
    } else if lqt {
        tb[0] = taud[0].conjugate();
        for ii in 1..ku {
            let m = (nu - 1 - ii) as i32;
            for jj in 0..ii {
                tb[tix(ii, jj)] = neg((taud[ii] * vd[vix(jj, ii)]).conjugate());
            }
            if m > 0 {
                let alpha = neg(taud[ii].conjugate());
                if complex {
                    let a = view2d(vd, vix(ii, ii + 1), ldvu, m);
                    let b = view2d(vd, vix(0, ii + 1), ldvu, m);
                    let cbuf: Vec<T> = (0..ii).map(|jj| tb[tix(ii, jj)]).collect();
                    let mut c = FortranArray::new(&cbuf, &[1, ii]);
                    gemm(
                        Trans::NoTranspose,
                        Trans::ConjugateTranspose,
                        1,
                        ii as i32,
                        m,
                        alpha,
                        &a,
                        ldv,
                        &b,
                        ldv,
                        one,
                        &mut c,
                        1,
                    )?;
                    for (jj, &val) in c.get_data().iter().enumerate() {
                        tb[tix(ii, jj)] = val;
                    }
                } else {
                    let a = view2d(vd, vix(0, ii + 1), ldvu, m);
                    let x = view(vd, vix(ii, ii + 1), strided_len(m, ldvu));
                    upd(&mut tb, ii, tix(ii, 0), ldtu, &|y| {
                        gemv(
                            Trans::NoTranspose,
                            ii as i32,
                            m,
                            alpha,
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
            tri(
                &mut tb,
                Uplo::Lower,
                Trans::Transpose,
                ii,
                0,
                tix(ii, 0),
                ldtu,
            )?;
            tb[tix(ii, ii)] = taud[ii].conjugate();
        }
    } else if ql {
        tb[tix(ku - 1, ku - 1)] = taud[ku - 1];
        for i in 2..=ku {
            let (kmi, nmi) = (ku - i, nu - i); // 0-based KMI-1, NMI-1
            tb[tix(kmi, kmi)] = taud[kmi];
            for j in 1..i {
                tb[tix(kmi + j, kmi)] = neg(taud[kmi] * vd[vix(nmi, kmi + j)].conjugate());
            }
            let m = (nu - i) as i32;
            if m > 0 {
                let a = view2d(vd, vix(0, kmi + 1), ldvu, (i - 1) as i32);
                let x = view(vd, vix(0, kmi), strided_len(m, 1));
                let alpha = neg(taud[kmi]);
                upd(&mut tb, i - 1, tix(kmi + 1, kmi), 1, &|y| {
                    gemv(trans, m, (i - 1) as i32, alpha, &a, ldv, &x, 1, one, y, 1)
                })?;
            }
            tri(
                &mut tb,
                Uplo::Lower,
                Trans::NoTranspose,
                i - 1,
                tix(kmi + 1, kmi + 1),
                tix(kmi + 1, kmi),
                1,
            )?;
        }
    } else if rq {
        tb[tix(ku - 1, ku - 1)] = taud[ku - 1];
        for i in 2..=ku {
            let (kmi, nmi) = (ku - i, nu - i);
            tb[tix(kmi, kmi)] = taud[kmi];
            for j in 1..i {
                tb[tix(kmi + j, kmi)] = neg(taud[kmi] * vd[vix(kmi + j, nmi)]);
            }
            let m = (nu - i) as i32;
            if m > 0 {
                let a = view2d(vd, vix(kmi + 1, 0), ldvu, m);
                let alpha = neg(taud[kmi]);
                if complex {
                    let b = view2d(vd, vix(kmi, 0), ldvu, m);
                    let cbuf: Vec<T> = (1..i).map(|j| tb[tix(kmi + j, kmi)]).collect();
                    let mut c = FortranArray::new(&cbuf, &[i - 1, 1]);
                    gemm(
                        Trans::NoTranspose,
                        Trans::ConjugateTranspose,
                        (i - 1) as i32,
                        1,
                        m,
                        alpha,
                        &a,
                        ldv,
                        &b,
                        ldv,
                        one,
                        &mut c,
                        (i - 1) as i32,
                    )?;
                    for (j, &val) in c.get_data().iter().enumerate() {
                        tb[tix(kmi + 1 + j, kmi)] = val;
                    }
                } else {
                    let x = view(vd, vix(kmi, 0), strided_len(m, ldvu));
                    upd(&mut tb, i - 1, tix(kmi + 1, kmi), 1, &|y| {
                        gemv(
                            Trans::NoTranspose,
                            (i - 1) as i32,
                            m,
                            alpha,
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
            tri(
                &mut tb,
                Uplo::Lower,
                Trans::NoTranspose,
                i - 1,
                tix(kmi + 1, kmi + 1),
                tix(kmi + 1, kmi),
                1,
            )?;
        }
    } else if rqt {
        tb[tix(ku - 1, ku - 1)] = taud[ku - 1].conjugate();
        for i in 2..=ku {
            let (kmi, nmi) = (ku - i, nu - i);
            tb[tix(kmi, kmi)] = taud[kmi].conjugate();
            for j in 1..i {
                tb[tix(kmi, kmi + j)] = neg((taud[kmi] * vd[vix(kmi + j, nmi)]).conjugate());
            }
            let m = (nu - i) as i32;
            if m > 0 {
                let alpha = neg(taud[kmi].conjugate());
                if complex {
                    let a = view2d(vd, vix(kmi, 0), ldvu, m);
                    let b = view2d(vd, vix(kmi + 1, 0), ldvu, m);
                    let cbuf: Vec<T> = (1..i).map(|j| tb[tix(kmi, kmi + j)]).collect();
                    let mut c = FortranArray::new(&cbuf, &[1, i - 1]);
                    gemm(
                        Trans::NoTranspose,
                        Trans::ConjugateTranspose,
                        1,
                        (i - 1) as i32,
                        m,
                        alpha,
                        &a,
                        ldv,
                        &b,
                        ldv,
                        one,
                        &mut c,
                        1,
                    )?;
                    for (j, &val) in c.get_data().iter().enumerate() {
                        tb[tix(kmi, kmi + 1 + j)] = val;
                    }
                } else {
                    let a = view2d(vd, vix(kmi + 1, 0), ldvu, m);
                    let x = view(vd, vix(kmi, 0), strided_len(m, ldvu));
                    upd(&mut tb, i - 1, tix(kmi, kmi + 1), ldtu, &|y| {
                        gemv(
                            Trans::NoTranspose,
                            (i - 1) as i32,
                            m,
                            alpha,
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
            tri(
                &mut tb,
                Uplo::Upper,
                Trans::Transpose,
                i - 1,
                tix(kmi + 1, kmi + 1),
                tix(kmi, kmi + 1),
                ldtu,
            )?;
        }
    }
    t.get_data_mut().copy_from_slice(&tb);
    Ok(())
}
