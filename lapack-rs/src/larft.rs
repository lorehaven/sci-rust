//! Builds the triangular factor of a block reflector — general, recursive
//! version.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larft` forms the `k` by `k` triangular factor `T` of a block reflector
//! `H`, defined as a product of `k` elementary reflectors — the same
//! quantity [`crate::larft_lvl2`] computes, but for any `n`/`k` rather than
//! only the sizes small enough for that routine's `O(n*k^2)` unblocked
//! algorithm to be efficient:
//!
//! - `H = H(1) H(2) ... H(k)` if `direct = Forward`, giving `H = I - V*T*V^H`,
//! - `H = H(k) ... H(2) H(1)` if `direct = Backward`, giving `H = I - V*T^H*V^H`.
//!
//! # Arguments
//! - `direct`: `Forward` or `Backward`.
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
//! for the same reason [`crate::larft_lvl2`] does: it routes the algorithm
//! through the public, validated `trmm`/`gemm`, and forwarding whatever they
//! report is strictly safer than a panic if this routine's own offset/length
//! arithmetic ever has a bug. For any valid `n`/`k`/`ldv`/`ldt`, it always
//! returns `Ok(())`.
//!
//! # Note
//! The reference is `RECURSIVE`: below a crossover order `NX` (from
//! `ILAENV(3, "?LARFT", DIRECT//STOREV, N, K, -1, -1)` — the whole reason
//! `larft_lvl2`/`ilaenv`/`iparmq` all landed before this routine could), it
//! delegates to the unblocked [`crate::larft_lvl2`] directly; above it, it
//! splits `K` reflectors into two halves of `L = K/2` and `K - L`, builds
//! each half's `T` factor *recursively* (on genuinely disjoint sub-blocks of
//! `V`/`TAU`/`T` — this crate's recursive calls simply reslice the same
//! `&[T]`/`&mut [T]` the caller passed in, since the two halves never
//! overlap, matching the reference's raw pointer-shifted `V(L+1, L+1)`/
//! `T(L+1, L+1)`-style array arguments), then combines them into one
//! off-diagonal block (`T_{1,2}` for `Forward`, `T_{2,1}` for `Backward`) via
//! a self-term fill, a `TRMM`, a `GEMM`, and two more `TRMM`s. That
//! off-diagonal block reads the two already-built diagonal blocks (`T_{1,1}`/
//! `T_{2,2}`) while being built itself — the same self-aliased-sub-region
//! situation [`crate::larft_lvl2`]'s own `TRMV` self-application hit — so the
//! two diagonal blocks are copied out read-only via `view2d` and the
//! off-diagonal block is built through one `with_slice_mut2d`-style
//! copy-out/mutate/copy-back spanning its *entire* construction (all four
//! BLAS calls against one local copy), not a separate round-trip per call.
//! There are four `Direct`x`Storev` branches (named `QR`/`LQ`/`QL`/`RQ` in
//! the reference, after the factorizations that use each layout), each with
//! its own offsets — checked branch-by-branch against its own source lines,
//! not assumed symmetric, per this crate's now-standard practice for
//! multi-branch routines. The complex forms diverge exactly the way
//! `larft_lvl2`'s did: `CONJG` on the self-term fill, and `Trans::Transpose`
//! becomes `Trans::ConjugateTranspose` on the `GEMM`/`TRMM` calls the
//! reference spells `'Transpose'`/`'Conjugate'` — both already-established
//! `trans`-parameter idioms, reused verbatim rather than rediscovered. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::trmm::{ctrmm, dtrmm, strmm, ztrmm};
use crate::error::Result;
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::larft_lvl2::{check_larft_flags, view, view2d};
use crate::larft_lvl2::{clarft_lvl2, dlarft_lvl2, slarft_lvl2, zlarft_lvl2};
use crate::options::{Diag, Direct, Side, Storev, Trans, Uplo};

/// Real Single Precision implementation of `larft`
///
/// # Errors
///
/// See the module docs.
pub fn slarft(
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
    larft(
        direct,
        storev,
        n,
        k,
        v.get_data(),
        ldv,
        tau.get_data(),
        t.get_data_mut(),
        ldt,
        "SLARFT",
        Trans::Transpose,
        slarft_lvl2,
        strmm,
        sgemm,
        slacpy,
    )
}

/// Real Double Precision implementation of `larft`
///
/// # Errors
///
/// See the module docs.
pub fn dlarft(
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
    larft(
        direct,
        storev,
        n,
        k,
        v.get_data(),
        ldv,
        tau.get_data(),
        t.get_data_mut(),
        ldt,
        "DLARFT",
        Trans::Transpose,
        dlarft_lvl2,
        dtrmm,
        dgemm,
        dlacpy,
    )
}

/// Complex Single Precision implementation of `larft`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn clarft(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v: &FortranArray<num_core::complex::Complex<f32>>,
    ldv: i32,
    tau: &FortranArray<num_core::complex::Complex<f32>>,
    t: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldt: i32,
) -> Result<()> {
    larft(
        direct,
        storev,
        n,
        k,
        v.get_data(),
        ldv,
        tau.get_data(),
        t.get_data_mut(),
        ldt,
        "CLARFT",
        Trans::ConjugateTranspose,
        clarft_lvl2,
        ctrmm,
        cgemm,
        clacpy,
    )
}

/// Complex Double Precision implementation of `larft`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zlarft(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v: &FortranArray<num_core::complex::Complex<f64>>,
    ldv: i32,
    tau: &FortranArray<num_core::complex::Complex<f64>>,
    t: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldt: i32,
) -> Result<()> {
    larft(
        direct,
        storev,
        n,
        k,
        v.get_data(),
        ldv,
        tau.get_data(),
        t.get_data_mut(),
        ldt,
        "ZLARFT",
        Trans::ConjugateTranspose,
        zlarft_lvl2,
        ztrmm,
        zgemm,
        zlacpy,
    )
}

type LarftLvl2<T> = fn(
    Direct,
    Storev,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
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
type Lacpy<T> = fn(Option<Uplo>, i32, i32, &FortranArray<T>, i32, &mut FortranArray<T>, i32);

/// Applies `f` to the `(ld, cols)`-shaped sub-block of `data` starting at
/// 0-based `offset`, through a copy, writing the result back afterward — the
/// general (arbitrary `cols`) counterpart to [`crate::larft_lvl2`]'s
/// single-column `with_slice_mut2d`, needed here because the off-diagonal
/// combine block (`T_{1,2}`/`T_{2,1}`) is `l` by `k - l`, not `l` by `1`.
#[allow(clippy::cast_sign_loss)]
fn with_slice_mut2d<T: Number>(
    data: &mut [T],
    offset: usize,
    ld: usize,
    cols: i32,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let offset = offset.min(data.len());
    let colsu = cols.max(0) as usize;
    let end = (offset + ld * colsu).min(data.len());
    let mut buf = FortranArray::new(&data[offset..end], &[ld, colsu.max(1)]);
    f(&mut buf)?;
    data[offset..end].copy_from_slice(buf.get_data());
    Ok(())
}

/// Generic kernel, shared by all four precisions. Operates on raw slices
/// (rather than `FortranArray`s) throughout the recursion so that splitting
/// `V`/`TAU`/`T` into sub-blocks for the two recursive calls is a plain
/// reslice — no copying — since `FortranArray::new` always copies and this
/// crate's `Index` machinery only ever adds value once a leaf BLAS call
/// actually needs a `&FortranArray`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn larft<T: Scalar<Real = R> + Number, R: RealScalar>(
    direct: Direct,
    storev: Storev,
    n: i32,
    k: i32,
    v_data: &[T],
    ldv: i32,
    tau_data: &[T],
    t_data: &mut [T],
    ldt: i32,
    name: &str,
    trans: Trans,
    larft_lvl2: LarftLvl2<T>,
    trmm: Trmm<T>,
    gemm: Gemm<T>,
    lacpy: Lacpy<T>,
) -> Result<()> {
    check_larft_flags(direct, storev)?;
    if n == 0 || k == 0 {
        return Ok(());
    }
    if n == 1 || k == 1 {
        let transposed = (direct == Direct::Forward && storev == Storev::Transposed)
            || (direct == Direct::Transposed && storev == Storev::Rowwise);
        t_data[0] = if transposed {
            tau_data[0].conjugate()
        } else {
            tau_data[0]
        };
        return Ok(());
    }

    let opts = format!("{}{}", direct.to_char(), storev.to_char());
    let nx = ilaenv(3, name, &opts, n, k, -1, -1);
    let ldvu = ldv.unsigned_abs() as usize;
    let ldtu = ldt.unsigned_abs() as usize;

    if k < nx {
        let nu = n.unsigned_abs() as usize;
        let ku = k.unsigned_abs() as usize;
        let vcols = match storev {
            Storev::Columnwise => ku,
            Storev::Rowwise | Storev::Transposed => nu,
        } as i32;
        let v_arr = view2d(v_data, 0, ldvu, vcols);
        let tau_arr = view(tau_data, 0, ku);
        return with_slice_mut2d(t_data, 0, ldtu, k, |t_arr| {
            larft_lvl2(direct, storev, n, k, &v_arr, ldv, &tau_arr, t_arr, ldt)
        });
    }

    let one = T::one();
    let neg_one = T::zero() - one;
    let l = (k / 2) as usize;
    let ku = k as usize;
    let nu = n as usize;
    let kl = ku - l; // K - L
    let nk = nu - ku; // N - K, always >= 0 (N >= K is a precondition)

    let vidx = |row: usize, col: usize| col * ldvu + row;
    let tidx = |row: usize, col: usize| col * ldtu + row;

    let dirf = direct == Direct::Forward;
    let colv = storev == Storev::Columnwise;
    let (lqt, rqt) = (
        dirf && storev == Storev::Transposed,
        direct == Direct::Transposed && storev == Storev::Rowwise,
    );

    if dirf && colv {
        // QR: forward direction, column storage. T = [T11 T12; 0 T22].
        larft(
            direct, storev, n, l as i32, v_data, ldv, tau_data, t_data, ldt, name, trans,
            larft_lvl2, trmm, gemm, lacpy,
        )?;
        let voff2 = vidx(l, l);
        let toff2 = tidx(l, l);
        larft(
            direct,
            storev,
            (nu - l) as i32,
            kl as i32,
            &v_data[voff2..],
            ldv,
            &tau_data[l..],
            &mut t_data[toff2..],
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;

        let a11 = view2d(t_data, tidx(0, 0), ldtu, l as i32);
        let a22 = view2d(t_data, tidx(l, l), ldtu, kl as i32);
        let v22 = view2d(v_data, vidx(l, l), ldvu, kl as i32);
        let v31 = view2d(v_data, vidx(ku, 0), ldvu, l as i32);
        let v32 = view2d(v_data, vidx(ku, l), ldvu, kl as i32);
        with_slice_mut2d(t_data, tidx(0, l), ldtu, kl as i32, |t12| {
            for jj in 0..l {
                for ii in 0..kl {
                    t12[(jj + 1, ii + 1)] = v_data[vidx(l + ii, jj)].conjugate();
                }
            }
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                l as i32,
                kl as i32,
                one,
                &v22,
                ldv,
                t12,
                ldt,
            )?;
            gemm(
                trans,
                Trans::NoTranspose,
                l as i32,
                kl as i32,
                nk as i32,
                one,
                &v31,
                ldv,
                &v32,
                ldv,
                one,
                t12,
                ldt,
            )?;
            trmm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                neg_one,
                &a11,
                ldt,
                t12,
                ldt,
            )?;
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                one,
                &a22,
                ldt,
                t12,
                ldt,
            )
        })?;
    } else if dirf && storev == Storev::Rowwise {
        // LQ: forward direction, row storage. T = [T11 T12; 0 T22].
        larft(
            direct, storev, n, l as i32, v_data, ldv, tau_data, t_data, ldt, name, trans,
            larft_lvl2, trmm, gemm, lacpy,
        )?;
        let voff2 = vidx(l, l);
        let toff2 = tidx(l, l);
        larft(
            direct,
            storev,
            (nu - l) as i32,
            kl as i32,
            &v_data[voff2..],
            ldv,
            &tau_data[l..],
            &mut t_data[toff2..],
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;

        let a11 = view2d(t_data, tidx(0, 0), ldtu, l as i32);
        let a22 = view2d(t_data, tidx(l, l), ldtu, kl as i32);
        let v_lacpy = view2d(v_data, vidx(0, l), ldvu, kl as i32);
        let v22 = view2d(v_data, vidx(l, l), ldvu, kl as i32);
        let v13 = view2d(v_data, vidx(0, ku), ldvu, nk as i32);
        let v23 = view2d(v_data, vidx(l, ku), ldvu, nk as i32);
        with_slice_mut2d(t_data, tidx(0, l), ldtu, kl as i32, |t12| {
            lacpy(None, l as i32, kl as i32, &v_lacpy, ldv, t12, ldt);
            trmm(
                Side::Right,
                Uplo::Upper,
                trans,
                Diag::Unit,
                l as i32,
                kl as i32,
                one,
                &v22,
                ldv,
                t12,
                ldt,
            )?;
            gemm(
                Trans::NoTranspose,
                trans,
                l as i32,
                kl as i32,
                nk as i32,
                one,
                &v13,
                ldv,
                &v23,
                ldv,
                one,
                t12,
                ldt,
            )?;
            trmm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                neg_one,
                &a11,
                ldt,
                t12,
                ldt,
            )?;
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                one,
                &a22,
                ldt,
                t12,
                ldt,
            )
        })?;
    } else if direct == Direct::Backward && colv {
        // QL: backward direction, column storage. T = [T11 0; T21 T22].
        larft(
            direct,
            storev,
            (nu - l) as i32,
            kl as i32,
            v_data,
            ldv,
            tau_data,
            t_data,
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;
        let voff2 = vidx(0, kl);
        let toff2 = tidx(kl, kl);
        larft(
            direct,
            storev,
            n,
            l as i32,
            &v_data[voff2..],
            ldv,
            &tau_data[kl..],
            &mut t_data[toff2..],
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;

        let a11 = view2d(t_data, 0, ldtu, kl as i32);
        let a22 = view2d(t_data, tidx(kl, kl), ldtu, l as i32);
        let v21 = view2d(v_data, vidx(nk, 0), ldvu, kl as i32);
        let v12 = view2d(v_data, vidx(0, kl), ldvu, l as i32);
        let v11 = view2d(v_data, 0, ldvu, kl as i32);
        with_slice_mut2d(t_data, tidx(kl, 0), ldtu, kl as i32, |t21| {
            for jj in 0..kl {
                for ii in 0..l {
                    t21[(ii + 1, jj + 1)] = v_data[vidx(nk + jj, kl + ii)].conjugate();
                }
            }
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                l as i32,
                kl as i32,
                one,
                &v21,
                ldv,
                t21,
                ldt,
            )?;
            gemm(
                trans,
                Trans::NoTranspose,
                l as i32,
                kl as i32,
                nk as i32,
                one,
                &v12,
                ldv,
                &v11,
                ldv,
                one,
                t21,
                ldt,
            )?;
            trmm(
                Side::Left,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                neg_one,
                &a22,
                ldt,
                t21,
                ldt,
            )?;
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                one,
                &a11,
                ldt,
                t21,
                ldt,
            )
        })?;
    } else if direct == Direct::Backward {
        // RQ: backward direction, row storage. T = [T11 0; T21 T22].
        larft(
            direct,
            storev,
            (nu - l) as i32,
            kl as i32,
            v_data,
            ldv,
            tau_data,
            t_data,
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;
        let voff2 = vidx(kl, 0);
        let toff2 = tidx(kl, kl);
        larft(
            direct,
            storev,
            n,
            l as i32,
            &v_data[voff2..],
            ldv,
            &tau_data[kl..],
            &mut t_data[toff2..],
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;

        let a11 = view2d(t_data, 0, ldtu, kl as i32);
        let a22 = view2d(t_data, tidx(kl, kl), ldtu, l as i32);
        let v_lacpy = view2d(v_data, vidx(kl, nk), ldvu, kl as i32);
        let v12 = view2d(v_data, vidx(0, nk), ldvu, kl as i32);
        let v21 = view2d(v_data, vidx(kl, 0), ldvu, nk as i32);
        let v11 = view2d(v_data, 0, ldvu, nk as i32);
        with_slice_mut2d(t_data, tidx(kl, 0), ldtu, kl as i32, |t21| {
            lacpy(None, l as i32, kl as i32, &v_lacpy, ldv, t21, ldt);
            trmm(
                Side::Right,
                Uplo::Lower,
                trans,
                Diag::Unit,
                l as i32,
                kl as i32,
                one,
                &v12,
                ldv,
                t21,
                ldt,
            )?;
            gemm(
                Trans::NoTranspose,
                trans,
                l as i32,
                kl as i32,
                nk as i32,
                one,
                &v21,
                ldv,
                &v11,
                ldv,
                one,
                t21,
                ldt,
            )?;
            trmm(
                Side::Left,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                neg_one,
                &a22,
                ldt,
                t21,
                ldt,
            )?;
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                l as i32,
                kl as i32,
                one,
                &a11,
                ldt,
                t21,
                ldt,
            )
        })?;
    } else if lqt {
        // LQT: forward direction, row storage, transposed T. T = [T11 0; T21 T22].
        larft(
            direct, storev, n, l as i32, v_data, ldv, tau_data, t_data, ldt, name, trans,
            larft_lvl2, trmm, gemm, lacpy,
        )?;
        let voff2 = vidx(l, l);
        let toff2 = tidx(l, l);
        larft(
            direct,
            storev,
            (nu - l) as i32,
            kl as i32,
            &v_data[voff2..],
            ldv,
            &tau_data[l..],
            &mut t_data[toff2..],
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;
        let a11 = view2d(t_data, 0, ldtu, l as i32);
        let a22 = view2d(t_data, tidx(l, l), ldtu, kl as i32);
        let v22 = view2d(v_data, vidx(l, l), ldvu, kl as i32);
        let v23 = view2d(v_data, vidx(l, ku), ldvu, nk as i32);
        let v13 = view2d(v_data, vidx(0, ku), ldvu, nk as i32);
        with_slice_mut2d(t_data, tidx(l, 0), ldtu, l as i32, |t21| {
            for ii in 0..kl {
                for jj in 0..l {
                    t21[(ii + 1, jj + 1)] = v_data[vidx(jj, l + ii)].conjugate();
                }
            }
            trmm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                kl as i32,
                l as i32,
                one,
                &v22,
                ldv,
                t21,
                ldt,
            )?;
            gemm(
                Trans::NoTranspose,
                trans,
                kl as i32,
                l as i32,
                nk as i32,
                one,
                &v23,
                ldv,
                &v13,
                ldv,
                one,
                t21,
                ldt,
            )?;
            trmm(
                Side::Left,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                kl as i32,
                l as i32,
                neg_one,
                &a22,
                ldt,
                t21,
                ldt,
            )?;
            trmm(
                Side::Right,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                kl as i32,
                l as i32,
                one,
                &a11,
                ldt,
                t21,
                ldt,
            )
        })?;
    } else if rqt {
        // RQT: row storage, transposed direction. T = [T11 T12; 0 T22].
        larft(
            direct,
            storev,
            (nu - l) as i32,
            kl as i32,
            v_data,
            ldv,
            tau_data,
            t_data,
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;
        let voff2 = vidx(kl, 0);
        let toff2 = tidx(kl, kl);
        larft(
            direct,
            storev,
            n,
            l as i32,
            &v_data[voff2..],
            ldv,
            &tau_data[kl..],
            &mut t_data[toff2..],
            ldt,
            name,
            trans,
            larft_lvl2,
            trmm,
            gemm,
            lacpy,
        )?;
        let a11 = view2d(t_data, 0, ldtu, kl as i32);
        let a22 = view2d(t_data, tidx(kl, kl), ldtu, l as i32);
        let v12 = view2d(v_data, vidx(0, nk), ldvu, kl as i32);
        let v11 = view2d(v_data, 0, ldvu, nk as i32);
        let v21 = view2d(v_data, vidx(kl, 0), ldvu, nk as i32);
        with_slice_mut2d(t_data, tidx(0, kl), ldtu, l as i32, |t12| {
            for ii in 0..kl {
                for jj in 0..l {
                    t12[(ii + 1, jj + 1)] = v_data[vidx(kl + jj, nk + ii)].conjugate();
                }
            }
            trmm(
                Side::Left,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                kl as i32,
                l as i32,
                one,
                &v12,
                ldv,
                t12,
                ldt,
            )?;
            gemm(
                Trans::NoTranspose,
                trans,
                kl as i32,
                l as i32,
                nk as i32,
                one,
                &v11,
                ldv,
                &v21,
                ldv,
                one,
                t12,
                ldt,
            )?;
            trmm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                kl as i32,
                l as i32,
                neg_one,
                &a11,
                ldt,
                t12,
                ldt,
            )?;
            trmm(
                Side::Right,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                kl as i32,
                l as i32,
                one,
                &a22,
                ldt,
                t12,
                ldt,
            )
        })?;
    }

    Ok(())
}
