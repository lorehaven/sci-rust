//! Zero-padded windows into flat `FortranArray` storage for translated routines.
//!
//! A Fortran call such as `CALL DGEQRF( M, N, A( I, J ), LDA, ... )` hands the
//! callee a pointer into the middle of an array. These helpers copy the
//! addressed range out as a compact array, reading zeros past the end of the
//! source, and copy it back afterwards, skipping what lies past the end.

#![allow(
    clippy::redundant_pub_crate,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use fortran_array::prelude::*;
use num::complex::Complex;

/// Bitwise equality, so that a window write-back distinguishes `-0.0` from `0.0`.
pub(crate) trait SameBits {
    fn same_bits(&self, o: &Self) -> bool;
}
impl SameBits for f32 {
    fn same_bits(&self, o: &Self) -> bool {
        self.to_bits() == o.to_bits()
    }
}
impl SameBits for f64 {
    fn same_bits(&self, o: &Self) -> bool {
        self.to_bits() == o.to_bits()
    }
}
impl SameBits for i32 {
    fn same_bits(&self, o: &Self) -> bool {
        self == o
    }
}
impl SameBits for Complex<f32> {
    fn same_bits(&self, o: &Self) -> bool {
        self.re.to_bits() == o.re.to_bits() && self.im.to_bits() == o.im.to_bits()
    }
}
impl SameBits for Complex<f64> {
    fn same_bits(&self, o: &Self) -> bool {
        self.re.to_bits() == o.re.to_bits() && self.im.to_bits() == o.im.to_bits()
    }
}

/// `len` entries of `a` from the 0-based flat offset `off`.
pub(crate) fn vwin<X: Number>(a: &FortranArray<X>, off: i32, len: i32) -> FortranArray<X> {
    let (off, len) = (off.max(0) as usize, len.max(1) as usize);
    let d = a.get_data();
    let mut v = vec![X::zero(); len];
    let n = d.len().saturating_sub(off).min(len);
    v[..n].copy_from_slice(&d[off.min(d.len())..off.min(d.len()) + n]);
    FortranArray::new(&v, &[len])
}

/// Writes back the entries of the window that the call changed (`orig` is the window as copied out),
/// so that two windows over one region cannot undo each other.
pub(crate) fn vput_<X: Number + SameBits>(
    a: &mut FortranArray<X>,
    off: i32,
    len: i32,
    w: &FortranArray<X>,
    orig: &FortranArray<X>,
) {
    let (off, len) = (off.max(0) as usize, len.max(1) as usize);
    let d = a.get_data_mut();
    let (wd, od) = (w.get_data(), orig.get_data());
    for k in 0..len {
        if off + k < d.len() && !wd[k].same_bits(&od[k]) {
            d[off + k] = wd[k];
        }
    }
}

/// A `ld`-by-`cols` window starting at the 0-based flat offset `off`.
pub(crate) fn mwin<X: Number>(
    a: &FortranArray<X>,
    off: i32,
    ld: i32,
    cols: i32,
) -> FortranArray<X> {
    let (ld, cols) = (ld.max(1) as usize, cols.max(1) as usize);
    let d = a.get_data();
    let off = off.max(0) as usize;
    let mut v = vec![X::zero(); ld * cols];
    let n = d.len().saturating_sub(off).min(ld * cols);
    v[..n].copy_from_slice(&d[off.min(d.len())..off.min(d.len()) + n]);
    FortranArray::new(&v, &[ld, cols])
}

/// Writes back the entries of the matrix window that the call changed.
pub(crate) fn mput_<X: Number + SameBits>(
    a: &mut FortranArray<X>,
    off: i32,
    ld: i32,
    cols: i32,
    w: &FortranArray<X>,
    orig: &FortranArray<X>,
) {
    let (ld, cols) = (ld.max(1) as usize, cols.max(1) as usize);
    let d = a.get_data_mut();
    let off = off.max(0) as usize;
    let (wd, od) = (w.get_data(), orig.get_data());
    for k in 0..ld * cols {
        if off + k < d.len() && !wd[k].same_bits(&od[k]) {
            d[off + k] = wd[k];
        }
    }
}

/// The `work(1)` a workspace query of `?ormqr`, `?ormlq` or `?ormql` (and the unitary forms)
/// returns.
pub(crate) fn orm_query(
    name: &str,
    side: crate::options::Side,
    trans: crate::options::Trans,
    m: i32,
    n: i32,
    k: i32,
) -> i32 {
    let nw = if side == crate::options::Side::Left {
        n.max(1)
    } else {
        m.max(1)
    };
    let nb = 64.min(crate::ilaenv::ilaenv(
        1,
        name,
        &format!("{}{}", side.to_char(), trans.to_char()),
        m,
        n,
        k,
        -1,
    ));
    nw * nb + 65 * nb
}
