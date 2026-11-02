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
use num_core::complex::Complex;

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
pub(crate) fn vwin<X: Number>(a: &impl AsMat<X>, off: i32, len: i32) -> FortranArray<X> {
    let (off, len) = (off.max(0) as usize, len.max(1) as usize);
    let d = a.as_mat().get_data();
    let n = d.len().saturating_sub(off).min(len);
    let mut v = Vec::with_capacity(len);
    v.extend_from_slice(&d[off.min(d.len())..off.min(d.len()) + n]);
    v.resize(len, X::zero());
    FortranArray::from_vec(v, &[len])
}

/// Writes back the entries of the window that the call changed (`orig` is the window as copied out),
/// so that two windows over one region cannot undo each other.
pub(crate) fn vput_<X: Number + SameBits>(
    a: &mut impl AsMatMut<X>,
    off: i32,
    len: i32,
    w: &FortranArray<X>,
    orig: &FortranArray<X>,
) {
    let (off, len) = (off.max(0) as usize, len.max(1) as usize);
    let mut av = a.as_mat_mut();
    let d = av.get_data_mut();
    let (wd, od) = (w.get_data(), orig.get_data());
    let dl = d.len();
    let m = len.min(dl.saturating_sub(off));
    let at = off.min(dl);
    for ((dst, x), o) in d[at..at + m].iter_mut().zip(&wd[..m]).zip(&od[..m]) {
        if !x.same_bits(o) {
            *dst = *x;
        }
    }
}

/// The `n` entries `a[off + k*|inc|]`, `k = 0..n`, gathered into a compact
/// array (zeros past the end of `a`). A vector routine given this window and
/// the increment `signum(inc)` sees exactly the elements it would have
/// visited through `inc`.
pub(crate) fn swin<X: Number>(a: &impl AsMat<X>, off: i32, n: i32, inc: i32) -> FortranArray<X> {
    let (off, n, step) = (
        off.max(0) as usize,
        n.max(1) as usize,
        inc.unsigned_abs() as usize,
    );
    let d = a.as_mat().get_data();
    let v: Vec<X> = (0..n)
        .map(|k| d.get(off + k * step).copied().unwrap_or_else(X::zero))
        .collect();
    FortranArray::from_vec(v, &[n])
}

/// Scatters the entries of a [`swin`] window the call changed back to `a`.
pub(crate) fn sput_<X: Number + SameBits>(
    a: &mut impl AsMatMut<X>,
    off: i32,
    n: i32,
    inc: i32,
    w: &FortranArray<X>,
    orig: &FortranArray<X>,
) {
    let (off, n, step) = (
        off.max(0) as usize,
        n.max(1) as usize,
        inc.unsigned_abs() as usize,
    );
    let mut av = a.as_mat_mut();
    let d = av.get_data_mut();
    let (wd, od) = (w.get_data(), orig.get_data());
    for k in 0..n {
        let at = off + k * step;
        if at < d.len() && !wd[k].same_bits(&od[k]) {
            d[at] = wd[k];
        }
    }
}

/// A `ld`-by-`cols` window starting at the 0-based flat offset `off`.
pub(crate) fn mwin<X: Number>(a: &impl AsMat<X>, off: i32, ld: i32, cols: i32) -> FortranArray<X> {
    let (ld, cols) = (ld.max(1) as usize, cols.max(1) as usize);
    let d = a.as_mat().get_data();
    let off = off.max(0) as usize;
    let n = d.len().saturating_sub(off).min(ld * cols);
    let mut v = Vec::with_capacity(ld * cols);
    v.extend_from_slice(&d[off.min(d.len())..off.min(d.len()) + n]);
    v.resize(ld * cols, X::zero());
    FortranArray::from_vec(v, &[ld, cols])
}

/// Writes back the entries of the matrix window that the call changed.
pub(crate) fn mput_<X: Number + SameBits>(
    a: &mut impl AsMatMut<X>,
    off: i32,
    ld: i32,
    cols: i32,
    w: &FortranArray<X>,
    orig: &FortranArray<X>,
) {
    let (ld, cols) = (ld.max(1) as usize, cols.max(1) as usize);
    let mut av = a.as_mat_mut();
    let d = av.get_data_mut();
    let off = off.max(0) as usize;
    let (wd, od) = (w.get_data(), orig.get_data());
    let dl = d.len();
    let m = (ld * cols).min(dl.saturating_sub(off));
    let at = off.min(dl);
    for ((dst, x), o) in d[at..at + m].iter_mut().zip(&wd[..m]).zip(&od[..m]) {
        if !x.same_bits(o) {
            *dst = *x;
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

/// The tail of `d` from the 0-based flat offset `off` as a one-column view (no copy), for callees
/// that would otherwise get a [`vwin`] window.
pub(crate) fn rview<X: Number>(d: &[X], off: i32) -> MatRef<'_, X> {
    let t = &d[(off.max(0) as usize).min(d.len())..];
    MatRef::new(t, t.len().max(1), t.len(), 1)
}

/// [`rview`] for a callee that writes: the changes land in `d`.
pub(crate) fn wview<X: Number>(d: &mut [X], off: i32) -> MatMut<'_, X> {
    let at = (off.max(0) as usize).min(d.len());
    let t = &mut d[at..];
    let n = t.len();
    MatMut::new(t, n.max(1), n, 1)
}

/// A `ld`-by-`cols` view starting at the 0-based flat offset `off`, for kernels that take views.
pub(crate) fn mview<X: Number>(d: &[X], off: i32, ld: i32, cols: i32) -> MatRef<'_, X> {
    let t = &d[(off.max(0) as usize).min(d.len())..];
    MatRef::new(
        t,
        ld.max(1) as usize,
        ld.max(1) as usize,
        cols.max(1) as usize,
    )
}

/// [`mview`] for a kernel that writes.
pub(crate) fn mwview<X: Number>(d: &mut [X], off: i32, ld: i32, cols: i32) -> MatMut<'_, X> {
    let at = (off.max(0) as usize).min(d.len());
    MatMut::new(
        &mut d[at..],
        ld.max(1) as usize,
        ld.max(1) as usize,
        cols.max(1) as usize,
    )
}

/// `K` disjoint mutable pieces of `d`: piece `i` starts at `offs[i]` and ends where the next higher
/// offset starts (the last one at the end of `d`). The offsets must differ; the pieces come back in the
/// order of `offs`. For callees that get several arguments out of one workspace.
pub(crate) fn split_windows<X, const K: usize>(d: &mut [X], offs: [i32; K]) -> [&mut [X]; K] {
    let mut order: [usize; K] = std::array::from_fn(|i| i);
    order.sort_by_key(|&i| offs[i]);
    let mut out: [Option<&mut [X]>; K] = std::array::from_fn(|_| None);
    let (mut rest, mut base) = (d, 0usize);
    for (n, &i) in order.iter().enumerate() {
        let at = (offs[i].max(0) as usize).min(base + rest.len()).max(base);
        let (_, tail) = rest.split_at_mut(at - base);
        base = at;
        let cut = order.get(n + 1).map_or(tail.len(), |&j| {
            ((offs[j].max(0) as usize).min(base + tail.len()).max(base)) - base
        });
        assert!(
            n + 1 == K || cut > 0 || offs[order[n + 1]] != offs[i],
            "windows start at the same place"
        );
        let (mine, after) = tail.split_at_mut(cut);
        out[i] = Some(mine);
        rest = after;
        base += cut;
    }
    out.map(|o| o.expect("every window is placed"))
}

/// `K` disjoint mutable pieces of `d`: piece `i` is `d[off_i..off_i + len_i]`, clipped to `d` and to the
/// start of the next piece (windows the generator left running to the end of the array). The pieces come back
/// in the order given. For callees that get several arguments out of one workspace, each argument being a
/// contiguous run (a vector, or a matrix block of a one-dimensional array).
pub(crate) fn split_ranges<X, const K: usize>(
    d: &mut [X],
    ranges: [(i32, i32); K],
) -> [&mut [X]; K] {
    let n = d.len();
    let clip = |(o, l): (i32, i32)| {
        let a = (o.max(0) as usize).min(n);
        (a, (a + l.max(0) as usize).min(n))
    };
    let mut order: [usize; K] = std::array::from_fn(|i| i);
    order.sort_by_key(|&i| clip(ranges[i]).0);
    let mut out: [Option<&mut [X]>; K] = std::array::from_fn(|_| None);
    let (mut rest, mut base) = (d, 0usize);
    for (pos, &i) in order.iter().enumerate() {
        let (a, mut b) = clip(ranges[i]);
        if let Some(&j) = order.get(pos + 1) {
            b = b.min(clip(ranges[j]).0.max(a));
        }
        let (_, tail) = rest.split_at_mut(a - base);
        let (mine, after) = tail.split_at_mut(b - a);
        out[i] = Some(mine);
        rest = after;
        base = b;
    }
    out.map(|o| o.expect("every window is placed"))
}

/// Two disjoint tails of one slice, starting at `o1` and `o2`: each runs up to the start of the
/// other (the last to the end), so callers that need two blocks of one array at once can hold
/// both mutably. `o1` and `o2` must differ.
pub(crate) fn split2_mut<X>(d: &mut [X], o1: usize, o2: usize) -> (&mut [X], &mut [X]) {
    assert_ne!(o1, o2, "blocks must not start at the same place");
    if o1 < o2 {
        let (lo, hi) = d.split_at_mut(o2);
        (&mut lo[o1..], hi)
    } else {
        let (lo, hi) = d.split_at_mut(o1);
        (hi, &mut lo[o2..])
    }
}
