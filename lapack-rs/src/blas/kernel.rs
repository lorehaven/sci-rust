//! The register-tiled column update behind the Level 3 kernels:
//!
//! ```text
//! C(i, j) := C(i, j) +- t(0, j) * A(i, 0) +- t(1, j) * A(i, 1) +- ...
//! ```
//!
//! A block of `W` rows by `NR` columns of `C` is held in registers while all the terms are applied to it, so `C` is
//! loaded and stored once instead of once per term, and each column of `A` is loaded once for `NR` columns of `C`.
//! Every element of `C` still receives its terms one by one in `l` order, with one multiplication and one addition
//! each: the reference's operations in the reference's order, hence the same bits.

#![allow(
    clippy::inline_always,
    reason = "these must be compiled into their caller, to take its instruction set (`wide`)"
)]

use fortran_array::prelude::*;
use num_core::simd::{has_avx512, wide};

/// Terms applied per pass, and rows per pass over the terms: they keep the walked part of `A` in cache.
const KC: usize = 256;
const MC: usize = 512;

/// Multiply-adds below which the plain column loop beats setting up the tiles.
const SMALL: usize = 4096;

/// The number of columns of `C` that a tile holds: callers that must hand over `C` in groups (a triangle) use it.
pub fn group_width<N>() -> usize {
    if has_avx512() && core::mem::size_of::<N>() <= 8 {
        6
    } else {
        4
    }
}

/// `C += sum_l t(l, j) * col(l)` (`-=` when `SUB`) for the `m` by `n` block `C`, `l` from 0 to `k - 1`.
///
/// Column `j` of `C` starts at `c[j * ldc]`; `col(l)` is the `m` (or more) elements of the column that term `l` adds.
/// A term for which `t` returns `None` is skipped (the reference's zero guards).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn update<'a, N: Number + Scalar + 'a, const SUB: bool>(
    (m, n, k): (usize, usize, usize),
    col: impl Fn(usize) -> &'a [N],
    t: impl Fn(usize, usize) -> Option<N>,
    c: &mut [N],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    // Without the AVX-512 copy, complex single precision tiles are slower than the column loop (those elements have
    // the eight bytes of `f64` but the alignment of `f32`).
    if m * n * k < SMALL
        || (!has_avx512() && core::mem::size_of::<N>() == 8 && core::mem::align_of::<N>() == 4)
    {
        for j in 0..n {
            column::<N, SUB>(&mut c[j * ldc..][..m], k, &col, |l| t(l, j));
        }
        return;
    }
    // `W`: rows of a tile of `NR` columns, so that the tile takes about half of the vector registers.
    let dims = (m, n, k);
    match (core::mem::size_of::<N>(), has_avx512()) {
        (4, false) => blocks::<N, 16, 4, SUB>(dims, &col, &t, c, ldc),
        (8, false) => blocks::<N, 8, 4, SUB>(dims, &col, &t, c, ldc),
        (_, false) => blocks::<N, 4, 4, SUB>(dims, &col, &t, c, ldc),
        (4, true) => wide(|| blocks::<N, 32, 6, SUB>(dims, &col, &t, c, ldc)),
        (8, true) => wide(|| blocks::<N, 16, 6, SUB>(dims, &col, &t, c, ldc)),
        (_, true) => wide(|| blocks::<N, 8, 4, SUB>(dims, &col, &t, c, ldc)),
    }
}

/// [`update`] without the AVX-512 copy: for short runs of terms over columns that are not aligned to 64 bytes, where
/// it is measurably the slower one.
#[inline]
pub fn update_narrow<'a, N: Number + Scalar + 'a, const SUB: bool>(
    (m, n, k): (usize, usize, usize),
    col: impl Fn(usize) -> &'a [N],
    t: impl Fn(usize, usize) -> Option<N>,
    c: &mut [N],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if m * n * k < SMALL {
        for j in 0..n {
            column::<N, SUB>(&mut c[j * ldc..][..m], k, &col, |l| t(l, j));
        }
        return;
    }
    let dims = (m, n, k);
    match core::mem::size_of::<N>() {
        4 => blocks::<N, 16, 4, SUB>(dims, &col, &t, c, ldc),
        8 => blocks::<N, 8, 4, SUB>(dims, &col, &t, c, ldc),
        _ => blocks::<N, 4, 4, SUB>(dims, &col, &t, c, ldc),
    }
}

/// [`update`] on the upper or lower triangle of the `n` by `n` matrix `C`. `col(l, lo, hi)` is rows `lo..hi` of the
/// column of term `l`.
pub fn triangle<'a, N: Number + Scalar + 'a>(
    upper: bool,
    (n, k): (usize, usize),
    col: impl Fn(usize, usize, usize) -> &'a [N],
    t: impl Fn(usize, usize) -> Option<N>,
    c: &mut [N],
    ldc: usize,
) {
    let width = group_width::<N>();
    let mut square = Vec::new();
    for j0 in (0..n).step_by(width) {
        let w = width.min(n - j0);
        // The rows that every column of the group has, outside the square on the diagonal.
        let (lo, hi) = if upper { (0, j0) } else { (j0 + w, n) };
        if hi > lo {
            update::<N, false>(
                (hi - lo, w, k),
                |l| col(l, lo, hi),
                |l, q| t(l, j0 + q),
                &mut c[j0 * ldc + lo..],
                ldc,
            );
        }
        // Rows of column `q` of the square that belong to the triangle.
        let rows = |q: usize| if upper { (0, q + 1) } else { (q, w) };
        square.clear();
        square.resize(w * w, N::zero());
        for q in 0..w {
            let (r0, r1) = rows(q);
            let at = (j0 + q) * ldc + j0;
            square[q * w + r0..q * w + r1].copy_from_slice(&c[at + r0..at + r1]);
        }
        update::<N, false>(
            (w, w, k),
            |l| col(l, j0, j0 + w),
            |l, q| t(l, j0 + q),
            &mut square,
            w,
        );
        for q in 0..w {
            let (r0, r1) = rows(q);
            let at = (j0 + q) * ldc + j0;
            c[at + r0..at + r1].copy_from_slice(&square[q * w + r0..q * w + r1]);
        }
    }
}

/// Whether [`transposed_products`] is worth its copy of `A` for an `m` by `n` block of dot products of length `k`.
pub const fn pays_to_transpose(m: usize, n: usize, k: usize) -> bool {
    m >= 8 && n >= 4 && k >= 4 && m * n * k >= 2048
}

/// `op(A)ᵀ` of the `k` by `m` block starting at `a`, column-major `m` by `k`: what turns dot products down the columns
/// of `A` into column updates.
pub fn transpose<N: Number + Scalar>(
    a: &[N],
    lda: usize,
    (k, m): (usize, usize),
    conj: bool,
) -> Vec<N> {
    let mut at = vec![N::zero(); k * m];
    if k == 0 {
        return at;
    }
    for (i, col) in a.chunks(lda).take(m).enumerate() {
        for (x, &v) in at[i..].iter_mut().step_by(m).zip(&col[..k]) {
            *x = if conj { v.conjugate() } else { v };
        }
    }
    at
}

#[inline(always)]
fn blocks<'a, N: Number + Scalar + 'a, const W: usize, const NR: usize, const SUB: bool>(
    (m, n, k): (usize, usize, usize),
    col: &impl Fn(usize) -> &'a [N],
    t: &impl Fn(usize, usize) -> Option<N>,
    c: &mut [N],
    ldc: usize,
) {
    // The factors of the terms of one group of columns, and which of them are wanted.
    let mut many: Vec<([N; NR], u8)> = Vec::new();
    let mut l0 = 0;
    while l0 < k {
        let kc = KC.min(k - l0);
        let mut i0 = 0;
        while i0 < m {
            let mc = MC.min(m - i0);
            let cl = |l: usize| &col(l0 + l)[i0..i0 + mc];
            let mut j = 0;
            while j + NR <= n {
                let guard = factors(&mut many, kc, |l, q| t(l0 + l, j + q));
                let cj = &mut c[j * ldc + i0..];
                let mut i = 0;
                while i + W <= mc {
                    tile::<N, W, NR, SUB>(i, &cl, &many, guard, cj, ldc);
                    i += W;
                }
                while W > 8 && i + 8 <= mc {
                    tile::<N, 8, NR, SUB>(i, &cl, &many, guard, cj, ldc);
                    i += 8;
                }
                while i + 4 <= mc {
                    tile::<N, 4, NR, SUB>(i, &cl, &many, guard, cj, ldc);
                    i += 4;
                }
                while i < mc {
                    tile::<N, 1, NR, SUB>(i, &cl, &many, guard, cj, ldc);
                    i += 1;
                }
                j += NR;
            }
            while j < n {
                column::<N, SUB>(&mut c[j * ldc + i0..][..mc], kc, &cl, |l| t(l0 + l, j));
                j += 1;
            }
            i0 += mc;
        }
        l0 += kc;
    }
}

/// One column of `C`, four terms per pass: each element takes them in `l` order while it is in a register, so that
/// the column is loaded and stored once per four terms.
#[inline(always)]
fn column<'a, N: Number + Scalar + 'a, const SUB: bool>(
    c: &mut [N],
    k: usize,
    col: &impl Fn(usize) -> &'a [N],
    t: impl Fn(usize) -> Option<N>,
) {
    let mut l = 0;
    while l + 4 <= k {
        if let (Some(f0), Some(f1), Some(f2), Some(f3)) = (t(l), t(l + 1), t(l + 2), t(l + 3)) {
            add_four::<N, SUB>(
                c,
                (col(l), col(l + 1), col(l + 2), col(l + 3)),
                (f0, f1, f2, f3),
            );
            l += 4;
        } else {
            // A skipped term among them: take one and test again from the next.
            if let Some(f) = t(l) {
                add_one::<N, SUB>(c, col(l), f);
            }
            l += 1;
        }
    }
    while l < k {
        if let Some(f) = t(l) {
            add_one::<N, SUB>(c, col(l), f);
        }
        l += 1;
    }
}

/// `c += f * a` (`-=` when `SUB`). Inlined into its caller so that it is compiled for the caller's instruction set;
/// `c` is a parameter of its own so that the compiler knows nothing else aliases it.
#[inline(always)]
pub fn add_one<N: Number, const SUB: bool>(c: &mut [N], a: &[N], f: N) {
    for (x, &y) in c.iter_mut().zip(a) {
        if SUB {
            *x -= f * y;
        } else {
            *x += f * y;
        }
    }
}

/// [`add_one`] for four terms in turn: each element takes them in order while it is in a register.
#[inline(always)]
pub fn add_four<N: Number, const SUB: bool>(
    c: &mut [N],
    (a0, a1, a2, a3): (&[N], &[N], &[N], &[N]),
    (f0, f1, f2, f3): (N, N, N, N),
) {
    let n = c.len();
    let (a0, a1, a2, a3) = (&a0[..n], &a1[..n], &a2[..n], &a3[..n]);
    for (i, ci) in c.iter_mut().enumerate() {
        let mut x = *ci;
        if SUB {
            x -= f0 * a0[i];
            x -= f1 * a1[i];
            x -= f2 * a2[i];
            x -= f3 * a3[i];
        } else {
            x += f0 * a0[i];
            x += f1 * a1[i];
            x += f2 * a2[i];
            x += f3 * a3[i];
        }
        *ci = x;
    }
}

/// Collects the factors of `kc` terms for `NR` columns, one bit per wanted column. Returns whether any is skipped.
#[inline(always)]
fn factors<N: Number + Scalar, const NR: usize>(
    out: &mut Vec<([N; NR], u8)>,
    kc: usize,
    t: impl Fn(usize, usize) -> Option<N>,
) -> bool {
    let all = u8::MAX >> (8 - NR);
    let mut skipped = false;
    out.clear();
    out.extend((0..kc).map(|l| {
        let mut wanted = 0;
        let f = core::array::from_fn(|q| {
            t(l, q).map_or_else(N::zero, |f| {
                wanted |= 1 << q;
                f
            })
        });
        skipped |= wanted != all;
        (f, wanted)
    }));
    skipped
}

/// Rows `i .. i + W` of `NR` columns of `C`, all the terms.
#[inline(always)]
fn tile<'a, N: Number + Scalar + 'a, const W: usize, const NR: usize, const SUB: bool>(
    i: usize,
    col: &impl Fn(usize) -> &'a [N],
    terms: &[([N; NR], u8)],
    guard: bool,
    c: &mut [N],
    ldc: usize,
) {
    let mut v = [[N::zero(); W]; NR];
    for (q, vq) in v.iter_mut().enumerate() {
        vq.copy_from_slice(&c[q * ldc + i..][..W]);
    }
    if guard {
        for (l, (f, wanted)) in terms.iter().enumerate() {
            let al: &[N; W] = col(l)[i..]
                .first_chunk()
                .expect("the column has the tile's rows");
            for q in 0..NR {
                if wanted & (1 << q) != 0 {
                    add::<N, W, SUB>(&mut v[q], f[q], al);
                }
            }
        }
    } else {
        for (l, (f, _)) in terms.iter().enumerate() {
            let al: &[N; W] = col(l)[i..]
                .first_chunk()
                .expect("the column has the tile's rows");
            for q in 0..NR {
                add::<N, W, SUB>(&mut v[q], f[q], al);
            }
        }
    }
    for (q, vq) in v.iter().enumerate() {
        c[q * ldc + i..][..W].copy_from_slice(vq);
    }
}

#[inline(always)]
fn add<N: Number + Scalar, const W: usize, const SUB: bool>(v: &mut [N; W], f: N, a: &[N; W]) {
    for (x, &y) in v.iter_mut().zip(a) {
        if SUB {
            *x -= f * y;
        } else {
            *x += f * y;
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::suboptimal_flops,
    reason = "a fused multiply-add rounds differently from what is under test"
)]
mod tests {
    use num_core::complex::Complex;

    use super::*;

    /// Values without special structure; every seventh is zero, so that guards have something to skip.
    fn values(n: usize, seed: u32) -> impl Iterator<Item = f32> {
        (0..n).map(move |i| {
            let x = u32::try_from(i).unwrap_or(0).wrapping_mul(2_654_435_761) ^ seed;
            if x.is_multiple_of(7) {
                0.0
            } else {
                f32::from(u16::try_from(x >> 16).unwrap_or(0)) / 8192.0 - 4.0
            }
        })
    }

    /// The blocked update and the plain loops over the terms must give the same bits.
    fn check<N: Number + Scalar, const SUB: bool>(of: impl Fn(f32) -> N, bits: impl Fn(N) -> u64) {
        // Below and above `SMALL`, every tile height, left-over columns, and more than one block of terms.
        for (m, n, k) in [
            (3, 2, 5),
            (97, 1, 63),
            (131, 13, 37),
            (64, 12, 8),
            (45, 7, 300),
            (600, 5, 9),
        ] {
            let (lda, ldc) = (m + 1, m + 3);
            let a: Vec<N> = values(lda * k, 1).map(&of).collect();
            let factor: Vec<N> = values(k * n, 2).map(&of).collect();
            let mut c: Vec<N> = values(ldc * n, 3).map(&of).collect();
            let mut expected = c.clone();
            let t = |l: usize, j: usize| {
                let f = factor[j * k + l];
                (f != N::zero()).then_some(f)
            };
            for j in 0..n {
                for l in 0..k {
                    let Some(f) = t(l, j) else { continue };
                    for i in 0..m {
                        if SUB {
                            expected[j * ldc + i] -= f * a[l * lda + i];
                        } else {
                            expected[j * ldc + i] += f * a[l * lda + i];
                        }
                    }
                }
            }
            let mut narrow = c.clone();
            update::<N, SUB>((m, n, k), |l| &a[l * lda..][..m], t, &mut c, ldc);
            update_narrow::<N, SUB>((m, n, k), |l| &a[l * lda..][..m], t, &mut narrow, ldc);
            for ((&x, &y), &z) in c.iter().zip(&expected).zip(&narrow) {
                assert_eq!(bits(x), bits(y), "m={m} n={n} k={k}");
                assert_eq!(bits(z), bits(y), "narrow, m={m} n={n} k={k}");
            }
        }
    }

    #[test]
    fn the_blocked_update_matches_the_plain_loops() {
        check::<f32, false>(|x| x, |x| u64::from(x.to_bits()));
        check::<f64, false>(|x| f64::from(x) / 3.0, f64::to_bits);
        check::<f64, true>(|x| f64::from(x) / 3.0, f64::to_bits);
        check::<Complex<f32>, false>(
            |x| Complex::new(x, x / 3.0),
            |z| u64::from(z.re.to_bits()) << 32 | u64::from(z.im.to_bits()),
        );
        check::<Complex<f64>, true>(
            |x| Complex::new(f64::from(x), f64::from(x) / 3.0),
            |z| z.re.to_bits() ^ z.im.to_bits().rotate_left(17),
        );
    }

    #[test]
    fn the_triangle_update_leaves_the_other_triangle_alone() {
        let (n, k) = (41, 23);
        let a: Vec<f64> = values(n * k, 1).map(f64::from).collect();
        let original: Vec<f64> = values((n + 2) * n, 2).map(f64::from).collect();
        for upper in [false, true] {
            let t = |l: usize, j: usize| Some(a[l * n + j]).filter(|&f| f != 0.0);
            let mut c = original.clone();
            triangle::<f64>(
                upper,
                (n, k),
                |l, lo, hi| &a[l * n + lo..l * n + hi],
                t,
                &mut c,
                n + 2,
            );
            let mut expected = original.clone();
            for j in 0..n {
                let (lo, hi) = if upper { (0, j + 1) } else { (j, n) };
                for l in 0..k {
                    let Some(f) = t(l, j) else { continue };
                    for i in lo..hi {
                        expected[j * (n + 2) + i] += f * a[l * n + i];
                    }
                }
            }
            assert!(
                c.iter()
                    .zip(&expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "upper={upper}"
            );
        }
    }
}
