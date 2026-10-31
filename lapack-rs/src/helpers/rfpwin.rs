//! Windows into rectangular full packed arrays for the RFP drivers.
//!
//! The reference calls `DPOTRF( 'L', N1, A( N2 ), N, INFO )` and the like on
//! offsets into the packed array with the RFP leading dimension. Each helper
//! here copies the operand block out (zero padded where the block would run
//! past the end of the array, which the reference never touches), and
//! `wput` copies a result back.

#![allow(
    clippy::redundant_pub_crate,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use fortran_array::prelude::*;

use crate::error::Result;
use crate::options::{Diag, Uplo};

/// Per-precision pieces the RFP drivers need.
pub(crate) struct Kit<T: Number> {
    pub potrf: fn(Uplo, i32, &mut FortranArray<T>, i32) -> Result<i32>,
    pub trtri_name: &'static str,
    pub lauum_name: &'static str,
    pub complex: bool,
}

/// `rows x cols` block at 0-based `off` with leading dimension `ld`.
pub(crate) fn win<T: Number>(d: &[T], off: i32, ld: i32, rows: i32, cols: i32) -> FortranArray<T> {
    let (off, ld, rows, cols) = (
        off as usize,
        ld as usize,
        rows.max(0) as usize,
        cols.max(0) as usize,
    );
    if rows == 0 || cols == 0 {
        return FortranArray::new(&[T::zero()], &[1, 1]);
    }
    let mut v = vec![T::zero(); rows * cols];
    for j in 0..cols {
        for i in 0..rows {
            let p = off + j * ld + i;
            if p < d.len() {
                v[i + j * rows] = d[p];
            }
        }
    }
    FortranArray::new(&v, &[rows, cols])
}

/// Writes the block back.
pub(crate) fn wput<T: Number>(
    d: &mut [T],
    off: i32,
    ld: i32,
    rows: i32,
    cols: i32,
    m: &FortranArray<T>,
) {
    let (off, ld, rows, cols) = (
        off as usize,
        ld as usize,
        rows.max(0) as usize,
        cols.max(0) as usize,
    );
    if rows == 0 || cols == 0 {
        return;
    }
    let src = m.get_data();
    for j in 0..cols {
        for i in 0..rows {
            let p = off + j * ld + i;
            if p < d.len() {
                d[p] = src[i + j * rows];
            }
        }
    }
}

/// Leading dimension of a compact window.
pub(crate) fn ldw(rows: i32) -> i32 {
    rows.max(1)
}

pub(crate) fn potrf_w<T: Number>(
    kit: &Kit<T>,
    a: &mut [T],
    uplo: Uplo,
    n: i32,
    off: i32,
    ld: i32,
) -> i32 {
    let mut w = win(a, off, ld, n, n);
    let info = (kit.potrf)(uplo, n, &mut w, ldw(n)).unwrap_or(0);
    wput(a, off, ld, n, n, &w);
    info
}

pub(crate) fn trtri_w<T: Scalar + Number>(
    kit: &Kit<T>,
    a: &mut [T],
    uplo: Uplo,
    diag: Diag,
    n: i32,
    off: i32,
    ld: i32,
) -> i32 {
    let mut w = win(a, off, ld, n, n);
    let info =
        crate::trtri::trtri(uplo, diag, n, w.get_data_mut(), ldw(n), kit.trtri_name).unwrap_or(0);
    wput(a, off, ld, n, n, &w);
    info
}

pub(crate) fn lauum_w<T: Scalar + Number>(
    kit: &Kit<T>,
    a: &mut [T],
    uplo: Uplo,
    n: i32,
    off: i32,
    ld: i32,
) {
    let mut w = win(a, off, ld, n, n);
    let _ = crate::lauum::lauum(
        uplo,
        n,
        w.get_data_mut(),
        ldw(n),
        kit.complex,
        kit.lauum_name,
    );
    wput(a, off, ld, n, n, &w);
}
