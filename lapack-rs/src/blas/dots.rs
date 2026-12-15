//! Dot products of many columns of one matrix against a single vector.
//!
//! The transposed Level 3 kernels (`C(i,j) = sum_l A(l,i) * B(l,j)`) are
//! chains of dependent additions, so one dot product at a time is bound by the
//! latency of the add, not by the machine's throughput. The dot products for
//! different `i` are independent, so four run side by side here; each keeps
//! the reference's order (`l` ascending, `temp += a * b`), so every result is
//! bit-for-bit the one the scalar loop gives.

use fortran_array::prelude::*;

/// `sum_l op(A(l, i)) * op(b(l))` for the first `W` columns starting at `ao`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dots<N: Number + Scalar, const W: usize>(
    a: &[N],
    ao: usize,
    lda: usize,
    k: usize,
    conja: bool,
    b: &[N],
    bo: usize,
    bstep: usize,
    conjb: bool,
) -> [N; W] {
    let mut t = [N::zero(); W];
    if k == 0 {
        return t;
    }
    let cols: [&[N]; W] = core::array::from_fn(|w| &a[ao + w * lda..][..k]);
    for l in 0..k {
        let bl = if conjb {
            b[bo + l * bstep].conjugate()
        } else {
            b[bo + l * bstep]
        };
        for (tw, col) in t.iter_mut().zip(&cols) {
            let av = if conja { col[l].conjugate() } else { col[l] };
            *tw += av * bl;
        }
    }
    t
}

/// Calls `f(i, dot)` for each column `i` in `lo..hi` (0-based) of `A`, where
/// `dot = sum_l op(A(l, i)) * op(b(bo + l * bstep))` over `l < k`.
#[allow(clippy::too_many_arguments)]
pub fn for_each_dot<N: Number + Scalar>(
    a: &[N],
    lda: usize,
    k: usize,
    conja: bool,
    b: &[N],
    bo: usize,
    bstep: usize,
    conjb: bool,
    lo: usize,
    hi: usize,
    mut f: impl FnMut(usize, N),
) {
    let mut i = lo;
    while i + 4 <= hi {
        let t = dots::<N, 4>(a, i * lda, lda, k, conja, b, bo, bstep, conjb);
        for (w, tw) in t.into_iter().enumerate() {
            f(i + w, tw);
        }
        i += 4;
    }
    while i < hi {
        let [t] = dots::<N, 1>(a, i * lda, lda, k, conja, b, bo, bstep, conjb);
        f(i, t);
        i += 1;
    }
}

/// `y[i] += t * a[i]` over the common length, eight lanes at a time.
///
/// Every element is independent, so the order of the lanes changes nothing; the explicit
/// blocks of eight are what lets the compiler keep them in vector registers where the plain
/// zipped loop stays scalar.
#[inline]
pub fn axpy_add<N: Number + Scalar>(y: &mut [N], t: N, a: &[N]) {
    let n = y.len().min(a.len());
    let (y, a) = (&mut y[..n], &a[..n]);
    // Long runs of real data vectorise best as the plain zipped loop; short runs (a band) and
    // complex data do better with the blocks of eight.
    if n >= 64 && core::mem::size_of::<N>() == core::mem::size_of::<N::Real>() {
        for (yi, &ai) in y.iter_mut().zip(a) {
            *yi += t * ai;
        }
        return;
    }
    let (yc, yr) = y.as_chunks_mut::<8>();
    let (ac, ar) = a.as_chunks::<8>();
    for (y8, a8) in yc.iter_mut().zip(ac) {
        for lane in 0..8 {
            y8[lane] += t * a8[lane];
        }
    }
    for (yi, &ai) in yr.iter_mut().zip(ar) {
        *yi += t * ai;
    }
}

/// `y[i] -= t * a[i]` over the common length, eight lanes at a time (see [`axpy_add`]).
///
/// Never inlined: inside a large caller (`getf2`) the compiler's choice for these loops varied from build to build,
/// with a factor of 1.5 between them.
#[inline(never)]
pub fn axpy_sub<N: Number + Scalar>(y: &mut [N], t: N, a: &[N]) {
    let n = y.len().min(a.len());
    let (y, a) = (&mut y[..n], &a[..n]);
    // Long runs of real data vectorise best as the plain zipped loop; short runs (a band) and
    // complex data do better with the blocks of eight.
    if n >= 64 && core::mem::size_of::<N>() == core::mem::size_of::<N::Real>() {
        for (yi, &ai) in y.iter_mut().zip(a) {
            *yi -= t * ai;
        }
        return;
    }
    let (yc, yr) = y.as_chunks_mut::<8>();
    let (ac, ar) = a.as_chunks::<8>();
    for (y8, a8) in yc.iter_mut().zip(ac) {
        for lane in 0..8 {
            y8[lane] -= t * a8[lane];
        }
    }
    for (yi, &ai) in yr.iter_mut().zip(ar) {
        *yi -= t * ai;
    }
}
