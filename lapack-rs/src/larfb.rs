//! Applies a block reflector, or its transpose/conjugate transpose, to a
//! general rectangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larfb` applies a block reflector `H` (or `H^T`/`H^H`) to an `m` by `n`
//! matrix `C`, from the left or the right. `H` is represented in factored
//! form by `v`/`tau` (folded into `t`, the `k` by `k` triangular factor
//! [`crate::larft_lvl2`] or `larft` builds) rather than being formed
//! explicitly — see `v`'s layout in the reference doxygen's worked `n=5,
//! k=3` diagram, reproduced in the reference source.
//!
//! # Arguments
//! - `side`: Apply `H` from the `Left` or `Right`.
//! - `trans`: `NoTranspose` for `H`, `Transpose`/`ConjugateTranspose` for
//!   `H^T`/`H^H` (real forms only accept `Transpose`; complex forms only
//!   accept `ConjugateTranspose` — a caller-side distinction the reference
//!   also enforces).
//! - `direct`: `Forward` or `Backward` (see [`crate::larft_lvl2`]).
//! - `storev`: Whether each reflector's vector is a column or a row of `v`.
//! - `m`, `n`: The shape of `c`.
//! - `k`: The number of elementary reflectors (the order of `t`).
//! - `v`: The reflector vectors. `(ldv, k)` if `Columnwise`; `(ldv, m)` if
//!   `Rowwise` and `side = Left`; `(ldv, n)` if `Rowwise` and `side = Right`.
//! - `ldv`: Leading dimension of `v`.
//! - `t`: The `k` by `k` triangular factor.
//! - `ldt`: Leading dimension of `t`, `>= k`.
//! - `c`: The matrix to apply `H` to (mutated in place).
//! - `ldc`: Leading dimension of `c`, `>= max(1, m)`.
//! - `work`: Scratch space, `(ldwork, k)`.
//! - `ldwork`: Leading dimension of `work`. `>= max(1, n)` if `side = Left`,
//!   `>= max(1, m)` if `side = Right`.
//!
//! # Errors
//! The reference has no `INFO` — this crate returns [`Result`](crate::error::Result)
//! only because it routes every step through the public, validated
//! `trmm`/`gemm`, and forwarding whatever they report is strictly safer than
//! a panic if this routine's own offset/length arithmetic ever has a bug.
//! For any valid shape, it always returns `Ok(())`.
//!
//! # Note
//! `v`, `t`, `c`, and `work` are always four genuinely distinct
//! `FortranArray`s at this crate's API boundary, so — unlike
//! [`crate::larft_lvl2`]'s self-referential `T` build — every step here
//! *can* go through the public, validated `trmm`/`gemm` directly: `work` is
//! passed straight through (it's never a sub-block of anything else), and
//! `v`/`t`/`c` sub-blocks are addressed through bounded offset views (see
//! [`view2d`]) — read-only where the reference only ever reads a sub-block
//! (`v`'s two triangular halves, `c`'s not-yet-updated half when it's still
//! purely a `gemm` input), and copy-out/mutate/copy-back (see
//! [`with_slice_mut2d`]) only where the reference writes into a sub-block of
//! `c` that starts at a nonzero offset — the same reason [`crate::getf2`]
//! needs it, just for a plain offset rather than true self-aliasing.
//!
//! The four `side = Left` branches conjugate: each copies a row-block of `c`
//! into `work` (via `C^H` in the reference), and later subtracts `work`,
//! conjugated, back out of that same row-block. The four `side = Right`
//! branches never conjugate anywhere — `c`'s column-block is copied and
//! subtracted plain. Both are unified into one generic kernel by always
//! routing through `Scalar::conjugate()`, which is the identity for real
//! types, so `side = Left`'s two loops read as `.conjugate()` unconditionally
//! rather than a real/complex or even a `side`-conditional branch — this
//! crate's established `larft_lvl2`/`larf1f` pattern for exactly this shape
//! of reference divergence. The complex reference reaches the same bits a
//! different way — an explicit `ZLACGV` call right after the plain `ZCOPY`,
//! rather than folding the conjugate into the copy itself — but conjugation
//! is an exact sign-flip on the imaginary part for any finite float, so the
//! two orderings are bit-identical; there is no rounding step to get out of
//! order here, unlike the interleaved-accumulation traps this crate has hit
//! elsewhere.
//!
//! Wherever the reference hardcodes `'Transpose'`/`'Conjugate transpose'`
//! independent of the caller's own `trans` choice (every `V1`/`V2`
//! triangular-solve-style `*TRMM` call, and half of each accumulate/update
//! `*GEMM` pair), this crate takes that as an injected `ct` parameter —
//! `Trans::Transpose` for the real wrappers, `Trans::ConjugateTranspose` for
//! the complex ones — rather than hardcoding either. The one place the
//! reference *does* use the caller's raw `trans` (not its complement,
//! `transt`) is the `side = Right` branches' `W := W*T` / `W := W*T^T`
//! `*TRMM` call — `side = Left`'s equivalent step uses `transt` (`trans`'s
//! complement) instead; this asymmetry is in the reference itself, not an
//! error, so it is reproduced exactly rather than "fixed" into symmetry.
//!
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::trmm::{ctrmm, dtrmm, strmm, ztrmm};
use crate::error::Result;
use crate::options::{Diag, Direct, Side, Storev, Trans, Uplo};

/// Real Single Precision implementation of `larfb`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn slarfb(
    side: Side,
    trans: Trans,
    direct: Direct,
    storev: Storev,
    m: i32,
    n: i32,
    k: i32,
    v: &FortranArray<f32>,
    ldv: i32,
    t: &FortranArray<f32>,
    ldt: i32,
    c: &mut FortranArray<f32>,
    ldc: i32,
    work: &mut FortranArray<f32>,
    ldwork: i32,
) -> Result<()> {
    larfb(
        side,
        trans,
        direct,
        storev,
        m,
        n,
        k,
        v,
        ldv,
        t,
        ldt,
        c,
        ldc,
        work,
        ldwork,
        Trans::Transpose,
        strmm,
        sgemm,
    )
}

/// Real Double Precision implementation of `larfb`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dlarfb(
    side: Side,
    trans: Trans,
    direct: Direct,
    storev: Storev,
    m: i32,
    n: i32,
    k: i32,
    v: &FortranArray<f64>,
    ldv: i32,
    t: &FortranArray<f64>,
    ldt: i32,
    c: &mut FortranArray<f64>,
    ldc: i32,
    work: &mut FortranArray<f64>,
    ldwork: i32,
) -> Result<()> {
    larfb(
        side,
        trans,
        direct,
        storev,
        m,
        n,
        k,
        v,
        ldv,
        t,
        ldt,
        c,
        ldc,
        work,
        ldwork,
        Trans::Transpose,
        dtrmm,
        dgemm,
    )
}

/// Complex Single Precision implementation of `larfb`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn clarfb(
    side: Side,
    trans: Trans,
    direct: Direct,
    storev: Storev,
    m: i32,
    n: i32,
    k: i32,
    v: &FortranArray<num_core::complex::Complex<f32>>,
    ldv: i32,
    t: &FortranArray<num_core::complex::Complex<f32>>,
    ldt: i32,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldwork: i32,
) -> Result<()> {
    larfb(
        side,
        trans,
        direct,
        storev,
        m,
        n,
        k,
        v,
        ldv,
        t,
        ldt,
        c,
        ldc,
        work,
        ldwork,
        Trans::ConjugateTranspose,
        ctrmm,
        cgemm,
    )
}

/// Complex Double Precision implementation of `larfb`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zlarfb(
    side: Side,
    trans: Trans,
    direct: Direct,
    storev: Storev,
    m: i32,
    n: i32,
    k: i32,
    v: &FortranArray<num_core::complex::Complex<f64>>,
    ldv: i32,
    t: &FortranArray<num_core::complex::Complex<f64>>,
    ldt: i32,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldwork: i32,
) -> Result<()> {
    larfb(
        side,
        trans,
        direct,
        storev,
        m,
        n,
        k,
        v,
        ldv,
        t,
        ldt,
        c,
        ldc,
        work,
        ldwork,
        Trans::ConjugateTranspose,
        ztrmm,
        zgemm,
    )
}

/// A read-only offset view suitable for `trmm`/`gemm`'s matrix arguments:
/// `FortranArray`'s `(i, j)` indexing computes offsets from the array's own
/// declared `shape[0]`, not from the `lda` the caller happens to pass
/// alongside it, so that leading dimension must be baked into the shape
/// here to match. `cols` is the actual column count the caller is about to
/// address, not however many more columns happen to fit in `data` — `c`/`v`
/// can be far larger than any one sub-block this routine reads from them in
/// a given step, and `FortranArray::new` copies its input, so an unbounded
/// view would turn a bounded BLAS call into an `O(rows*cols)` copy of
/// everything from `offset` onward.
///
/// `offset` (and the resulting end) are clamped to `data.len()` rather than
/// trusted outright, for the same reason `larft_lvl2`'s views are: the
/// reference computes some addresses (e.g. `V(1, K+1)` when `N == K`)
/// unconditionally, safe there only because the matching `GEMM`/`TRMM`
/// dimension is `0` so the address is never dereferenced. Rust's
/// `&data[offset..]` has no such "compute but don't touch" allowance.
fn view2d<T: Number>(data: &[T], offset: usize, lda: usize, cols: i32) -> FortranArray<T> {
    let offset = offset.min(data.len());
    let cols = cols.max(0).unsigned_abs() as usize;
    let end = (offset + lda * cols).min(data.len());
    FortranArray::new(&data[offset..end], &[lda, cols.max(1)])
}

/// Applies `f` to the `(ld, cols)`-shaped sub-block of `data` starting at
/// 0-based `offset`, through a copy (since `gemm`'s `c` needs to be
/// `&mut FortranArray` and `FortranArray::new` can only ever copy), writing
/// the result back afterward. The copy preserves whatever `c` already held
/// there, which `gemm`'s `beta = 1` accumulation depends on.
fn with_slice_mut2d<T: Number>(
    data: &mut [T],
    offset: usize,
    lda: usize,
    cols: i32,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let offset = offset.min(data.len());
    let cols = cols.max(0).unsigned_abs() as usize;
    let end = (offset + lda * cols).min(data.len());
    let mut buf = FortranArray::new(&data[offset..end], &[lda, cols.max(1)]);
    f(&mut buf)?;
    data[offset..end].copy_from_slice(buf.get_data());
    Ok(())
}

type Trmm<T> = fn(
    Side,
    Uplo,
    Trans,
    Diag,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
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
/// by `mu`/`nu`/`ku`, which are `m`/`n`/`k`'s `unsigned_abs()`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cognitive_complexity
)]
fn larfb<T: Scalar<Real = R> + Number, R: RealScalar>(
    side: Side,
    trans: Trans,
    direct: Direct,
    storev: Storev,
    m: i32,
    n: i32,
    k: i32,
    v: &FortranArray<T>,
    ldv: i32,
    t: &FortranArray<T>,
    ldt: i32,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    ldwork: i32,
    ct: Trans,
    trmm: Trmm<T>,
    gemm: Gemm<T>,
) -> Result<()> {
    if m <= 0 || n <= 0 {
        return Ok(());
    }
    let one = T::one();
    let mu = m.unsigned_abs() as usize;
    let nu = n.unsigned_abs() as usize;
    let ku = k.unsigned_abs() as usize;
    let ldvu = ldv.unsigned_abs() as usize;
    let ldtu = ldt.unsigned_abs() as usize;
    let ldcu = ldc.unsigned_abs() as usize;

    let vidx = |row: usize, col: usize| col * ldvu + row;
    let tidx = |row: usize, col: usize| col * ldtu + row;
    let cidx = |row: usize, col: usize| col * ldcu + row;

    let transt = if trans == Trans::NoTranspose {
        ct
    } else {
        Trans::NoTranspose
    };

    // `side = Left`: `work(i, j) := conjugate(c(row_off + j, i))`, for
    // `i in 0..n`, `j in 0..k` — the `W := C^H` step every `side = Left`
    // branch starts with (`row_off` is `0` for `Forward`'s `C1`, `m - k` for
    // `Backward`'s `C2`).
    let copy_conj_rows = |c_data: &[T], work_data: &mut [T], row_off: usize| {
        for j in 0..ku {
            for i in 0..nu {
                work_data[j * ldwork.unsigned_abs() as usize + i] =
                    c_data[cidx(row_off + j, i)].conjugate();
            }
        }
    };
    // `side = Right`: `work(i, j) := c(i, col_off + j)`, no conjugate.
    let copy_plain_cols = |c_data: &[T], work_data: &mut [T], col_off: usize| {
        for j in 0..ku {
            for i in 0..mu {
                work_data[j * ldwork.unsigned_abs() as usize + i] = c_data[cidx(i, col_off + j)];
            }
        }
    };
    // `side = Left`: `c(row_off + j, i) -= conjugate(work(i, j))`.
    let sub_conj_rows = |c_data: &mut [T], work_data: &[T], row_off: usize| {
        for j in 0..ku {
            for i in 0..nu {
                c_data[cidx(row_off + j, i)] -=
                    work_data[j * ldwork.unsigned_abs() as usize + i].conjugate();
            }
        }
    };
    // `side = Right`: `c(i, col_off + j) -= work(i, j)`, no conjugate.
    let sub_plain_cols = |c_data: &mut [T], work_data: &[T], col_off: usize| {
        for j in 0..ku {
            for i in 0..mu {
                c_data[cidx(i, col_off + j)] -= work_data[j * ldwork.unsigned_abs() as usize + i];
            }
        }
    };

    // The transposed `'T'` flags exist only for `larft`; the reference treats
    // anything that is not `'C'`/`'F'` as row-wise/backward here.
    let storev = if storev == Storev::Transposed {
        Storev::Rowwise
    } else {
        storev
    };
    let direct = if direct == Direct::Transposed {
        Direct::Backward
    } else {
        direct
    };
    match (storev, direct, side) {
        // ---------------------------------------------------------------
        // STOREV = Columnwise, DIRECT = Forward: V1 (first K rows) unit
        // lower triangular.
        // ---------------------------------------------------------------
        (Storev::Columnwise, Direct::Forward, Side::Left) => {
            copy_conj_rows(c.get_data(), work.get_data_mut(), 0);
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                n,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            if m > k {
                let a = view2d(c.get_data(), cidx(ku, 0), ldcu, n);
                let v2 = view2d(v.get_data(), vidx(ku, 0), ldvu, k);
                gemm(
                    ct,
                    Trans::NoTranspose,
                    n,
                    k,
                    m - k,
                    one,
                    &a,
                    ldc,
                    &v2,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                transt,
                Diag::NonUnit,
                n,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if m > k {
                let v2 = view2d(v.get_data(), vidx(ku, 0), ldvu, k);
                with_slice_mut2d(c.get_data_mut(), cidx(ku, 0), ldcu, n, |cc| {
                    gemm(
                        Trans::NoTranspose,
                        ct,
                        m - k,
                        n,
                        k,
                        zero_minus_one(one),
                        &v2,
                        ldv,
                        work,
                        ldwork,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                ct,
                Diag::Unit,
                n,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            sub_conj_rows(c.get_data_mut(), work.get_data(), 0);
        }
        (Storev::Columnwise, Direct::Forward, Side::Right) => {
            copy_plain_cols(c.get_data(), work.get_data_mut(), 0);
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                m,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            if n > k {
                let a = view2d(c.get_data(), cidx(0, ku), ldcu, n - k);
                let v2 = view2d(v.get_data(), vidx(ku, 0), ldvu, k);
                gemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n - k,
                    one,
                    &a,
                    ldc,
                    &v2,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                trans,
                Diag::NonUnit,
                m,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if n > k {
                let v2 = view2d(v.get_data(), vidx(ku, 0), ldvu, k);
                with_slice_mut2d(c.get_data_mut(), cidx(0, ku), ldcu, n - k, |cc| {
                    gemm(
                        Trans::NoTranspose,
                        ct,
                        m,
                        n - k,
                        k,
                        zero_minus_one(one),
                        work,
                        ldwork,
                        &v2,
                        ldv,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                ct,
                Diag::Unit,
                m,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            sub_plain_cols(c.get_data_mut(), work.get_data(), 0);
        }
        // ---------------------------------------------------------------
        // STOREV = Columnwise, DIRECT = Backward: V2 (last K rows) unit
        // upper triangular.
        // ---------------------------------------------------------------
        (Storev::Columnwise, Direct::Backward, Side::Left) => {
            let row2 = mu - ku;
            copy_conj_rows(c.get_data(), work.get_data_mut(), row2);
            let v2 = view2d(v.get_data(), vidx(row2, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                n,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            if m > k {
                let a = view2d(c.get_data(), cidx(0, 0), ldcu, n);
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
                gemm(
                    ct,
                    Trans::NoTranspose,
                    n,
                    k,
                    m - k,
                    one,
                    &a,
                    ldc,
                    &v1,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                transt,
                Diag::NonUnit,
                n,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if m > k {
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
                with_slice_mut2d(c.get_data_mut(), cidx(0, 0), ldcu, n, |cc| {
                    gemm(
                        Trans::NoTranspose,
                        ct,
                        m - k,
                        n,
                        k,
                        zero_minus_one(one),
                        &v1,
                        ldv,
                        work,
                        ldwork,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v2 = view2d(v.get_data(), vidx(row2, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                ct,
                Diag::Unit,
                n,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            sub_conj_rows(c.get_data_mut(), work.get_data(), row2);
        }
        (Storev::Columnwise, Direct::Backward, Side::Right) => {
            // `V` is always `(LDV, K)` for `Columnwise`, but its row extent
            // matches `C`'s contracted dimension — `M` for `side = Left`,
            // `N` for `side = Right` (`LDV >= max(1, N)` here) — so `V2`'s
            // row offset is `N - K`, not `M - K`.
            let row2 = nu - ku;
            copy_plain_cols(c.get_data(), work.get_data_mut(), nu - ku);
            let v2 = view2d(v.get_data(), vidx(row2, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                m,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            if n > k {
                let a = view2d(c.get_data(), cidx(0, 0), ldcu, n - k);
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
                gemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    m,
                    k,
                    n - k,
                    one,
                    &a,
                    ldc,
                    &v1,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                trans,
                Diag::NonUnit,
                m,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if n > k {
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
                with_slice_mut2d(c.get_data_mut(), cidx(0, 0), ldcu, n - k, |cc| {
                    gemm(
                        Trans::NoTranspose,
                        ct,
                        m,
                        n - k,
                        k,
                        zero_minus_one(one),
                        work,
                        ldwork,
                        &v1,
                        ldv,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v2 = view2d(v.get_data(), vidx(row2, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                ct,
                Diag::Unit,
                m,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            sub_plain_cols(c.get_data_mut(), work.get_data(), nu - ku);
        }
        // ---------------------------------------------------------------
        // STOREV = Rowwise, DIRECT = Forward: V1 (first K columns) unit
        // upper triangular.
        // ---------------------------------------------------------------
        (Storev::Rowwise, Direct::Forward, Side::Left) => {
            copy_conj_rows(c.get_data(), work.get_data_mut(), 0);
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                ct,
                Diag::Unit,
                n,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            if m > k {
                let a = view2d(c.get_data(), cidx(ku, 0), ldcu, n);
                let v2 = view2d(v.get_data(), vidx(0, ku), ldvu, m - k);
                gemm(
                    ct,
                    ct,
                    n,
                    k,
                    m - k,
                    one,
                    &a,
                    ldc,
                    &v2,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                transt,
                Diag::NonUnit,
                n,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if m > k {
                let v2 = view2d(v.get_data(), vidx(0, ku), ldvu, m - k);
                with_slice_mut2d(c.get_data_mut(), cidx(ku, 0), ldcu, n, |cc| {
                    gemm(
                        ct,
                        ct,
                        m - k,
                        n,
                        k,
                        zero_minus_one(one),
                        &v2,
                        ldv,
                        work,
                        ldwork,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                n,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            sub_conj_rows(c.get_data_mut(), work.get_data(), 0);
        }
        (Storev::Rowwise, Direct::Forward, Side::Right) => {
            copy_plain_cols(c.get_data(), work.get_data_mut(), 0);
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                ct,
                Diag::Unit,
                m,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            if n > k {
                let a = view2d(c.get_data(), cidx(0, ku), ldcu, n - k);
                let v2 = view2d(v.get_data(), vidx(0, ku), ldvu, n - k);
                gemm(
                    Trans::NoTranspose,
                    ct,
                    m,
                    k,
                    n - k,
                    one,
                    &a,
                    ldc,
                    &v2,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                trans,
                Diag::NonUnit,
                m,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if n > k {
                let v2 = view2d(v.get_data(), vidx(0, ku), ldvu, n - k);
                with_slice_mut2d(c.get_data_mut(), cidx(0, ku), ldcu, n - k, |cc| {
                    gemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        n - k,
                        k,
                        zero_minus_one(one),
                        work,
                        ldwork,
                        &v2,
                        ldv,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                m,
                k,
                one,
                &v1,
                ldv,
                work,
                ldwork,
            )?;
            sub_plain_cols(c.get_data_mut(), work.get_data(), 0);
        }
        // ---------------------------------------------------------------
        // STOREV = Rowwise, DIRECT = Backward: V2 (last K columns) unit
        // lower triangular.
        // ---------------------------------------------------------------
        (Storev::Rowwise, Direct::Backward, Side::Left) => {
            let row2 = mu - ku;
            let col2 = mu - ku; // V's column offset for V2 (V has M columns, side=Left)
            copy_conj_rows(c.get_data(), work.get_data_mut(), row2);
            let v2 = view2d(v.get_data(), vidx(0, col2), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                ct,
                Diag::Unit,
                n,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            if m > k {
                let a = view2d(c.get_data(), cidx(0, 0), ldcu, n);
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, m - k);
                gemm(
                    ct,
                    ct,
                    n,
                    k,
                    m - k,
                    one,
                    &a,
                    ldc,
                    &v1,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                transt,
                Diag::NonUnit,
                n,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if m > k {
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, m - k);
                with_slice_mut2d(c.get_data_mut(), cidx(0, 0), ldcu, n, |cc| {
                    gemm(
                        ct,
                        ct,
                        m - k,
                        n,
                        k,
                        zero_minus_one(one),
                        &v1,
                        ldv,
                        work,
                        ldwork,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v2 = view2d(v.get_data(), vidx(0, col2), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                n,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            sub_conj_rows(c.get_data_mut(), work.get_data(), row2);
        }
        (Storev::Rowwise, Direct::Backward, Side::Right) => {
            let col2 = nu - ku; // C's column offset for C2
            let vcol2 = nu - ku; // V's column offset for V2 (V has N columns, side=Right)
            copy_plain_cols(c.get_data(), work.get_data_mut(), col2);
            let v2 = view2d(v.get_data(), vidx(0, vcol2), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                ct,
                Diag::Unit,
                m,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            if n > k {
                let a = view2d(c.get_data(), cidx(0, 0), ldcu, n - k);
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, n - k);
                gemm(
                    Trans::NoTranspose,
                    ct,
                    m,
                    k,
                    n - k,
                    one,
                    &a,
                    ldc,
                    &v1,
                    ldv,
                    one,
                    work,
                    ldwork,
                )?;
            }
            let tt = view2d(t.get_data(), tidx(0, 0), ldtu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                trans,
                Diag::NonUnit,
                m,
                k,
                one,
                &tt,
                ldt,
                work,
                ldwork,
            )?;
            if n > k {
                let v1 = view2d(v.get_data(), vidx(0, 0), ldvu, n - k);
                with_slice_mut2d(c.get_data_mut(), cidx(0, 0), ldcu, n - k, |cc| {
                    gemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m,
                        n - k,
                        k,
                        zero_minus_one(one),
                        work,
                        ldwork,
                        &v1,
                        ldv,
                        one,
                        cc,
                        ldc,
                    )
                })?;
            }
            let v2 = view2d(v.get_data(), vidx(0, vcol2), ldvu, k);
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                m,
                k,
                one,
                &v2,
                ldv,
                work,
                ldwork,
            )?;
            sub_plain_cols(c.get_data_mut(), work.get_data(), col2);
        }
        _ => unreachable!("the transposed flags are normalised above"),
    }
    Ok(())
}

/// `-1` expressed via the `Scalar`/`Number` API this crate's generic kernels
/// are restricted to (no bare numeric-literal-to-`T` conversion available).
fn zero_minus_one<T: Number>(one: T) -> T {
    T::zero() - one
}
