//! Level 2/3 BLAS calls on sub-blocks addressed by offset.
//!
//! The reference calls `DSYMV( UPLO, I-1, ONE, A, LDA, A( 1, I ), 1, ... )`,
//! `DSYR2K( ..., A( I+NB, I ), LDA, WORK( NB+1 ), LDWORK, ..., A( I+NB, I+NB ),
//! LDA )` and so on: operands that are windows into larger arrays. This
//! crate's BLAS takes whole arrays, so each helper here copies the window(s)
//! out into compact arrays, runs the crate's own kernel, and copies the
//! result back. Every kernel is deterministic in its inputs, so this is
//! bit-for-bit the same computation as the reference's in-place call.

// Crate-internal helpers addressed by element counts that are `usize` here and
// `i32` at the BLAS boundary (as in the reference's interfaces); the sizes are
// bounded by already-allocated arrays.
#![allow(
    clippy::redundant_pub_crate,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use fortran_array::prelude::*;

use crate::blas::symv::symv;
use crate::blas::syr2::syr2;
use crate::blas::syr2k::{her2k, syr2k};
use crate::error::Result;
use crate::options::Uplo;

/// A `rows x cols` block of `data` at 0-based `off` with leading dimension
/// `ld`, as a compact `rows x cols` array (an empty block gives a 1x1 one).
pub(crate) fn block<T: Number>(
    data: &[T],
    off: usize,
    ld: usize,
    rows: usize,
    cols: usize,
) -> FortranArray<T> {
    let mut v = Vec::with_capacity(rows * cols);
    for j in 0..cols {
        v.extend_from_slice(&data[off + j * ld..off + j * ld + rows]);
    }
    if v.is_empty() {
        return FortranArray::new(&[T::zero()], &[1, 1]);
    }
    FortranArray::from_vec(v, &[rows, cols])
}

/// Writes a compact `rows x cols` array back into the block at `off`.
pub(crate) fn put_block<T: Number>(
    data: &mut [T],
    off: usize,
    ld: usize,
    rows: usize,
    cols: usize,
    m: &FortranArray<T>,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let src = m.get_data();
    for j in 0..cols {
        data[off + j * ld..off + j * ld + rows].copy_from_slice(&src[j * rows..j * rows + rows]);
    }
}

/// A dense vector as an array (never empty).
pub(crate) fn vector<T: Number>(v: &[T]) -> FortranArray<T> {
    if v.is_empty() {
        return FortranArray::new(&[T::zero()], &[1]);
    }
    FortranArray::new(v, &[v.len()])
}

/// `y := alpha*A*x + beta*y` with `A` the symmetric/Hermitian `n x n` block
/// of `a` at `aoff` (leading dimension `lda`) and dense `x`, `y`.
pub(crate) fn symv_blk<T: Scalar + Number>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    alpha: T,
    a: &[T],
    aoff: usize,
    lda: usize,
    x: &[T],
    beta: T,
    y: &mut [T],
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let am = MatRef::new(&a[aoff..], lda, n, n);
    let xv = vector(&x[..n]);
    let mut yv = vector(&y[..n]);
    symv(
        herm, uplo, n as i32, alpha, &am, lda as i32, &xv, 1, beta, &mut yv, 1,
    )?;
    y[..n].copy_from_slice(&yv.get_data()[..n]);
    Ok(())
}

/// `A := alpha*x*y' + alpha*y*x' + A` (`'` = conjugate transpose when
/// `herm`) on the `n x n` block of `a` at `aoff`.
pub(crate) fn syr2_blk<T: Scalar + Number>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    alpha: T,
    x: &[T],
    y: &[T],
    a: &mut [T],
    aoff: usize,
    lda: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let mut am = MatMut::new(&mut a[aoff..], lda, n, n);
    let (xv, yv) = (vector(&x[..n]), vector(&y[..n]));
    syr2(
        herm, uplo, n as i32, alpha, &xv, 1, &yv, 1, &mut am, lda as i32,
    )?;
    Ok(())
}

/// `C := alpha*A*B' + alpha*B*A' + beta*C` (`'` = conjugate transpose when
/// `herm`), for the case where `A` and `C` are windows of
/// the *same* array (the reference's `DSYR2K( ..., A( I, 1 ), LDA, WORK, ...,
/// A, LDA )`): the `n x k` block `A` at `aoff` and the `n x n` block `C` at
/// `coff` both live in `ac`.
pub(crate) fn rank2k_same_blk<T: Scalar + Number>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    k: usize,
    alpha: T,
    (ac, aoff, coff, lda): (&mut [T], usize, usize, usize),
    (b, boff, ldb): (&[T], usize, usize),
    beta: T,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let am = block(ac, aoff, lda, n, k);
    let bm = block(b, boff, ldb, n, k);
    let mut cm = block(ac, coff, lda, n, n);
    let upper = uplo == Uplo::Upper;
    let (lda_, ldb_) = (am.get_shape()[0] as i32, bm.get_shape()[0] as i32);
    if herm {
        her2k(
            true,
            upper,
            n as i32,
            k as i32,
            alpha,
            &am,
            lda_,
            &bm,
            ldb_,
            beta.real_part(),
            &mut cm,
            n as i32,
        )?;
    } else {
        syr2k(
            true, upper, n as i32, k as i32, alpha, &am, lda_, &bm, ldb_, beta, &mut cm, n as i32,
        )?;
    }
    put_block(ac, coff, lda, n, n, &cm);
    Ok(())
}

/// `n` entries of `data` from 0-based `off`, `inc` apart, as a dense vector
/// (zero-padded to length one when `n == 0`).
pub(crate) fn vget<T: Number>(data: &[T], off: usize, inc: usize, n: usize) -> FortranArray<T> {
    if n == 0 {
        return FortranArray::new(&[T::zero()], &[1]);
    }
    let v: Vec<T> = if inc == 1 {
        data[off..off + n].to_vec()
    } else {
        (0..n).map(|k| data[off + k * inc]).collect()
    };
    FortranArray::from_vec(v, &[n])
}

/// Writes the first `n` entries of `v` back to the strided positions.
pub(crate) fn vput<T: Number>(
    data: &mut [T],
    off: usize,
    inc: usize,
    n: usize,
    v: &FortranArray<T>,
) {
    for (k, &x) in v.get_data().iter().take(n).enumerate() {
        data[off + k * inc] = x;
    }
}

/// A block as a compact array plus the leading dimension to pass with it.
pub(crate) fn blk<T: Number>(
    data: &[T],
    off: usize,
    ld: usize,
    rows: usize,
    cols: usize,
) -> (FortranArray<T>, i32) {
    (
        block(data, off, ld, rows, cols),
        i32::try_from(rows.max(1)).unwrap_or(i32::MAX),
    )
}
