//! Products of arrays: `dot`, `matmul`, `inner`, `outer`, `vdot`, `vecdot`, `matvec`, `vecmat`, `kron`, `tensordot`, `trace`,
//! `einsum`.
//!
//! Sums run in index order; NumPy hands floating-point products to BLAS, which adds in another order, so results can differ
//! in the last digits.

use crate::error::{NumError, Result};
use crate::ndarray::{NdArray, broadcast_shapes};
use crate::promotion::{Arith, Number, ResultType};
use num_core::Zero;

fn shape_text(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}

fn common<T: ResultType<U>, U: Copy>(
    a: &NdArray<T>,
    b: &NdArray<U>,
) -> (NdArray<T::Out>, NdArray<T::Out>) {
    (a.map(|&x| T::left(x)), b.map(|&y| T::right(y)))
}

fn dot_lane<T: Arith + Zero>(a: &[T], b: impl Iterator<Item = T>) -> T {
    a.iter()
        .copied()
        .zip(b)
        .fold(T::zero(), |acc, (x, y)| acc.add_(x.mul_(y)))
}

/// Columns of `b` and rows of `b` handled together, so that a block of `b` stays in cache while rows of `a` stream past.
const BLOCK_COLUMNS: usize = 512;
const BLOCK_ROWS: usize = 128;
/// Products with fewer multiply-adds than this run on one thread.
const THREAD_THRESHOLD: usize = 1 << 22;
/// [`THREAD_THRESHOLD`] and [`WORK_PER_THREAD`] of the matrix products: much smaller with the `unsafe` feature, whose pool
/// hands out a part in about a microsecond.
const MATRIX_THRESHOLD: usize = if cfg!(feature = "unsafe") {
    1 << 19
} else {
    THREAD_THRESHOLD
};
const MATRIX_PER_THREAD: usize = if cfg!(feature = "unsafe") {
    1 << 18
} else {
    WORK_PER_THREAD
};

/// Multiply-adds a thread must get to be worth its start (about a millisecond): measured, 8 threads beat 32 on a 256 square
/// product, and the thread count is capped as the elementwise kernels' is.
const WORK_PER_THREAD: usize = 1 << 21;

/// `c[rows] += a[rows] * b` for the rows `first..first + c.len() / m` of an `n` by `k` times `k` by `m` product. Every
/// `c[i][j]` adds `a[i][l] * b[l][j]` for `l` in order, from zero: the result does not depend on the blocking or threads.
fn gemm_rows<T: Number>(a: &[T], b: &[T], c: &mut [T], first: usize, k: usize, m: usize) {
    let rows = c.len().checked_div(m).unwrap_or(0);
    for jb in (0..m).step_by(BLOCK_COLUMNS) {
        let je = (jb + BLOCK_COLUMNS).min(m);
        for lb in (0..k).step_by(BLOCK_ROWS) {
            let le = (lb + BLOCK_ROWS).min(k);
            for i in 0..rows {
                let crow = &mut c[i * m + jb..i * m + je];
                let arow = &a[(first + i) * k..(first + i + 1) * k];
                // four rows of `b` to a pass over the row of `c`, which loads and stores it a quarter as often; the terms
                // are still added one after the other, in the order of `l`
                let fours = lb + (le - lb) / 4 * 4;
                for l in (lb..fours).step_by(4) {
                    let [a0, a1, a2, a3] = [arow[l], arow[l + 1], arow[l + 2], arow[l + 3]];
                    let row = |t: usize| &b[(l + t) * m + jb..(l + t) * m + je];
                    let n = crow.len();
                    let (b0, b1, b2, b3) = (&row(0)[..n], &row(1)[..n], &row(2)[..n], &row(3)[..n]);
                    for ((((cj, &x0), &x1), &x2), &x3) in
                        crow.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3)
                    {
                        *cj = cj
                            .add_(a0.mul_(x0))
                            .add_(a1.mul_(x1))
                            .add_(a2.mul_(x2))
                            .add_(a3.mul_(x3));
                    }
                }
                for (l, &av) in arow.iter().enumerate().take(le).skip(fours) {
                    let brow = &b[l * m + jb..l * m + je];
                    for (cj, &bj) in crow.iter_mut().zip(brow) {
                        *cj = cj.add_(av.mul_(bj));
                    }
                }
            }
        }
    }
}

/// The sum product of two equal-length slices with eight independent running sums (so the loop can use vector registers),
/// combined as NumPy combines its eight: deterministic, close to the exact value, not the same rounding as index order.
fn dot_unrolled_by<T: Arith + Zero>(
    n: usize,
    x: &impl Fn(usize) -> T,
    y: &impl Fn(usize) -> T,
) -> T {
    let mut r = [T::zero(); 8];
    let blocks = n / 8;
    for blk in 0..blocks {
        for (j, slot) in r.iter_mut().enumerate() {
            let i = blk * 8 + j;
            *slot = slot.add_(x(i).mul_(y(i)));
        }
    }
    let mut total = r[0]
        .add_(r[1])
        .add_(r[2].add_(r[3]))
        .add_(r[4].add_(r[5]).add_(r[6].add_(r[7])));
    for i in blocks * 8..n {
        total = total.add_(x(i).mul_(y(i)));
    }
    total
}

pub(crate) fn dot_unrolled<T: Arith + Zero>(a: &[T], b: &[T]) -> T {
    dot_unrolled_by(a.len().min(b.len()), &|i| a[i], &|i| b[i])
}

/// The `n` by `m` product of the row-major `n` by `k` matrix `a` and `k` by `m` matrix `b`, split over threads when large.
pub(crate) fn gemm<T: Number>(a: &[T], b: &[T], n: usize, k: usize, m: usize) -> Vec<T> {
    let mut c = vec![T::zero(); n * m];
    if n == 0 || m == 0 || k == 0 {
        return c;
    }
    if m == 1 {
        // a matrix times a vector: one contiguous dot product per row
        let work = n * k;
        if work >= THREAD_THRESHOLD && n > 1 {
            let threads = crate::parallel::cores()
                .min(n)
                .min(work / WORK_PER_THREAD)
                .max(1);
            let rows_per = n.div_ceil(threads);
            crate::pool::map(
                c.chunks_mut(rows_per).enumerate().collect(),
                |(t, chunk)| {
                    for (i, out) in chunk.iter_mut().enumerate() {
                        let row = t * rows_per + i;
                        *out = dot_unrolled(&a[row * k..(row + 1) * k], b);
                    }
                },
            );
        } else {
            for (i, out) in c.iter_mut().enumerate() {
                *out = dot_unrolled(&a[i * k..(i + 1) * k], b);
            }
        }
        return c;
    }
    let threads = if n * k * m >= MATRIX_THRESHOLD {
        crate::parallel::cores()
            .min(n)
            .min(n * k * m / MATRIX_PER_THREAD)
            .max(1)
    } else {
        1
    };
    if threads <= 1 {
        gemm_rows(a, b, &mut c, 0, k, m);
        return c;
    }
    let rows_per = n.div_ceil(threads);
    crate::pool::map(
        c.chunks_mut(rows_per * m).enumerate().collect(),
        |(t, chunk)| {
            gemm_rows(a, b, chunk, t * rows_per, k, m);
        },
    );
    c
}

/// `numpy.dot(a, b)`: the sum product over the last axis of `a` and the second-to-last of `b` (the only one for a vector).
///
/// # Errors
/// `ValueError` if the shapes are not aligned.
pub fn dot<T: ResultType<U>, U: Copy>(a: &NdArray<T>, b: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Number,
{
    if a.ndim() == 0 || b.ndim() == 0 {
        let (a, b) = common(a, b);
        return a.zip_with(&b, |&x, &y| x.mul_(y));
    }
    let k = a.shape()[a.ndim() - 1];
    let b_axis = if b.ndim() == 1 { 0 } else { b.ndim() - 2 };
    if b.shape()[b_axis] != k {
        return Err(NumError::value(format!(
            "shapes {} and {} not aligned: {k} (dim {}) != {} (dim {b_axis})",
            shape_text(a.shape()),
            shape_text(b.shape()),
            a.ndim() - 1,
            b.shape()[b_axis]
        )));
    }
    if a.ndim() == 1 && b.ndim() == 1 {
        // two vectors: one dot product, read in place when both are contiguous
        let total = a
            .with_contiguous(|sa| {
                b.with_contiguous(|sb| {
                    dot_unrolled_by(k, &|i| T::left(sa[i]), &|i| T::right(sb[i]))
                })
            })
            .flatten()
            .unwrap_or_else(|| {
                let (av, bv) = (a.to_vec(), b.to_vec());
                dot_unrolled_by(k, &|i| T::left(av[i]), &|i| T::right(bv[i]))
            });
        return NdArray::from_vec(vec![total], &[]);
    }
    let a_rows = a
        .size()
        .checked_div(k)
        .unwrap_or_else(|| a.shape()[..a.ndim() - 1].iter().product());
    let av: Vec<T::Out> = a.to_vec().into_iter().map(T::left).collect();
    let moved = b.moveaxis(&[isize::try_from(b_axis).unwrap_or(0)], &[0])?;
    let bv: Vec<T::Out> = moved.to_vec().into_iter().map(T::right).collect();
    let b_cols: usize = moved.shape()[1..].iter().product();
    let out = gemm(&av, &bv, a_rows, k, b_cols);
    let mut shape: Vec<usize> = a.shape()[..a.ndim() - 1].to_vec();
    shape.extend(
        b.shape()
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != b_axis)
            .map(|(_, &n)| n),
    );
    NdArray::from_vec(out, &shape)
}

/// `numpy.matmul(x1, x2)`: the matrix product, with stacks of matrices broadcast against each other and vectors promoted.
///
/// # Errors
/// `ValueError` for a scalar operand or inner dimensions that differ.
pub fn matmul<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Number,
{
    const SIGNATURE: &str = "gufunc signature (n?,k),(k,m?)->(n?,m?)";
    for (k, a) in [(0, x1.ndim()), (1, x2.ndim())] {
        if a == 0 {
            return Err(NumError::value(format!(
                "matmul: Input operand {k} does not have enough dimensions (has 0, {SIGNATURE} requires 1)"
            )));
        }
    }
    let (a, b) = common(x1, x2);
    let (a_vec, b_vec) = (a.ndim() == 1, b.ndim() == 1);
    let a = if a_vec { a.expand_dims(0)? } else { a };
    let b = if b_vec { b.expand_dims(1)? } else { b };
    let (n, k) = (a.shape()[a.ndim() - 2], a.shape()[a.ndim() - 1]);
    let (k2, m) = (b.shape()[b.ndim() - 2], b.shape()[b.ndim() - 1]);
    if k != k2 {
        return Err(NumError::value(format!(
            "matmul: Input operand 1 has a mismatch in its core dimension 0, with {SIGNATURE} (size {k2} is different from {k})"
        )));
    }
    let batch = broadcast_shapes(&[&a.shape()[..a.ndim() - 2], &b.shape()[..b.ndim() - 2]])?;
    let mut a_shape = batch.clone();
    a_shape.extend([n, k]);
    let mut b_shape = batch.clone();
    b_shape.extend([k, m]);
    let (av, bv) = (
        a.broadcast_to(&a_shape)?.to_vec(),
        b.broadcast_to(&b_shape)?.to_vec(),
    );
    let count: usize = batch.iter().product();
    let mut out = Vec::with_capacity(count * n * m);
    for t in 0..count {
        out.extend(gemm(
            &av[t * n * k..(t + 1) * n * k],
            &bv[t * k * m..(t + 1) * k * m],
            n,
            k,
            m,
        ));
    }
    let mut shape = batch;
    if !a_vec {
        shape.push(n);
    }
    if !b_vec {
        shape.push(m);
    }
    NdArray::from_vec(out, &shape)
}

/// `numpy.inner(a, b)`: the sum product over the last axes.
///
/// # Errors
/// `ValueError` if the last axes differ in length.
pub fn inner<T: ResultType<U>, U: Copy>(a: &NdArray<T>, b: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Arith + Zero,
{
    if a.ndim() == 1 && b.ndim() == 1 && a.shape() == b.shape() {
        // two vectors of one length: one dot product, read in place when both are contiguous
        let k = a.shape()[0];
        let total = a
            .with_contiguous(|sa| {
                b.with_contiguous(|sb| {
                    dot_unrolled_by(k, &|i| T::left(sa[i]), &|i| T::right(sb[i]))
                })
            })
            .flatten()
            .unwrap_or_else(|| {
                let (av, bv) = (a.to_vec(), b.to_vec());
                dot_unrolled_by(k, &|i| T::left(av[i]), &|i| T::right(bv[i]))
            });
        return NdArray::from_vec(vec![total], &[]);
    }
    let (a, b) = common(a, b);
    if a.ndim() == 0 || b.ndim() == 0 {
        return a.zip_with(&b, |&x, &y| x.mul_(y));
    }
    let (ka, kb) = (a.shape()[a.ndim() - 1], b.shape()[b.ndim() - 1]);
    if ka != kb {
        return Err(NumError::value(format!(
            "shapes {} and {} not aligned: {ka} (dim {}) != {kb} (dim {})",
            shape_text(a.shape()),
            shape_text(b.shape()),
            a.ndim() - 1,
            b.ndim() - 1
        )));
    }
    let (av, bv) = (a.c_data(), b.c_data());
    let (ra, rb) = (
        a.size().checked_div(ka).unwrap_or(0),
        b.size().checked_div(kb).unwrap_or(0),
    );
    let mut out = Vec::with_capacity(ra * rb);
    for i in 0..ra {
        for j in 0..rb {
            out.push(dot_unrolled(
                &av[i * ka..(i + 1) * ka],
                &bv[j * kb..(j + 1) * kb],
            ));
        }
    }
    let mut shape = a.shape()[..a.ndim() - 1].to_vec();
    shape.extend_from_slice(&b.shape()[..b.ndim() - 1]);
    NdArray::from_vec(out, &shape)
}

/// `numpy.outer(a, b)`: `a[i] * b[j]` for the flattened inputs.
///
/// # Errors
/// Never in practice.
pub fn outer<T: ResultType<U>, U: Copy>(a: &NdArray<T>, b: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Arith,
{
    let (av, bv) = (a.to_vec(), b.to_vec());
    let mut out = Vec::with_capacity(av.len() * bv.len());
    for &x in &av {
        let x = T::left(x);
        out.extend(bv.iter().map(|&y| x.mul_(T::right(y))));
    }
    NdArray::from_vec(out, &[av.len(), bv.len()])
}

/// `numpy.vdot(a, b)`: the dot product of the flattened arrays, the first conjugated (`sum(conj(a) * b)`; for real
/// arrays no conjugation).
///
/// # Errors
/// `ValueError` if the sizes differ.
pub fn vdot<T: ResultType<U>, U: Copy>(a: &NdArray<T>, b: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Arith + Zero,
{
    if a.size() != b.size() {
        return Err(NumError::value("vectors have different lengths"));
    }
    let (av, bv) = (a.c_data(), b.c_data());
    let total = dot_unrolled_by(av.len(), &|i| T::left(av[i]).conj_(), &|i| T::right(bv[i]));
    NdArray::from_vec(vec![total], &[])
}

/// `numpy.vecdot(x1, x2, axis)`: the sum product along `axis` with the first operand conjugated (as for `vdot`), the
/// rest broadcast.
///
/// # Errors
/// `ValueError` if the axis lengths differ or the shapes do not broadcast; `AxisError`.
pub fn vecdot<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
    axis: isize,
) -> Result<NdArray<T::Out>>
where
    T::Out: Arith + Zero,
{
    let (a, b) = common(x1, x2);
    let (ax_a, ax_b) = (
        crate::ndarray::normalize_axis_public(axis, a.ndim())?,
        crate::ndarray::normalize_axis_public(axis, b.ndim())?,
    );
    let (a, b) = (
        a.moveaxis(&[isize::try_from(ax_a).unwrap_or(0)], &[-1])?,
        b.moveaxis(&[isize::try_from(ax_b).unwrap_or(0)], &[-1])?,
    );
    if a.shape()[a.ndim() - 1] != b.shape()[b.ndim() - 1] {
        return Err(NumError::value(
            "vecdot: Input operand 1 has a mismatch in its core dimension 0",
        ));
    }
    let batch = broadcast_shapes(&[&a.shape()[..a.ndim() - 1], &b.shape()[..b.ndim() - 1]])?;
    let k = a.shape()[a.ndim() - 1];
    let (mut sa, mut sb) = (batch.clone(), batch.clone());
    sa.push(k);
    sb.push(k);
    let (av, bv) = (a.broadcast_to(&sa)?.to_vec(), b.broadcast_to(&sb)?.to_vec());
    let count: usize = batch.iter().product();
    let out = (0..count)
        .map(|t| {
            let lane: Vec<T::Out> = av[t * k..(t + 1) * k].iter().map(|&x| x.conj_()).collect();
            dot_lane(&lane, bv[t * k..(t + 1) * k].iter().copied())
        })
        .collect();
    NdArray::from_vec(out, &batch)
}

/// `numpy.matvec(x1, x2)`: a matrix (stack) times a vector (stack).
///
/// # Errors
/// `ValueError` for operands of too few dimensions or mismatched sizes.
pub fn matvec<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Number,
{
    if x1.ndim() < 2 || x2.ndim() < 1 {
        return Err(NumError::value(
            "matvec: Input operand does not have enough dimensions",
        ));
    }
    matmul(x1, &x2.expand_dims(-1)?)?.squeeze(Some(-1))
}

/// `numpy.vecmat(x1, x2)`: a vector (stack) times a matrix (stack).
///
/// # Errors
/// `ValueError` for operands of too few dimensions or mismatched sizes.
pub fn vecmat<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Number,
{
    if x1.ndim() < 1 || x2.ndim() < 2 {
        return Err(NumError::value(
            "vecmat: Input operand does not have enough dimensions",
        ));
    }
    matmul(&x1.expand_dims(-2)?, x2)?.squeeze(Some(-2))
}

/// `numpy.kron(a, b)`: the Kronecker product.
///
/// # Errors
/// Never in practice.
pub fn kron<T: ResultType<U>, U: Copy>(a: &NdArray<T>, b: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Arith,
{
    let nd = a.ndim().max(b.ndim());
    let pad = |s: &[usize]| {
        let mut v = vec![1; nd - s.len()];
        v.extend_from_slice(s);
        v
    };
    let (sa, sb) = (pad(a.shape()), pad(b.shape()));
    let shape: Vec<usize> = sa.iter().zip(&sb).map(|(x, y)| x * y).collect();
    let (av, bv) = (a.to_vec(), b.to_vec());
    if nd <= 2 {
        // as a matrix: row `ia0 * rows(b) + ib0` of the product holds `a[ia0, ia1] * b[ib0, ib1]` in the order of the loops
        let (a0, a1, b0, b1) = if nd == 2 {
            (sa[0], sa[1], sb[0], sb[1])
        } else {
            (1, sa[0], 1, sb[0])
        };
        let mut data = Vec::with_capacity(av.len() * bv.len());
        for ra in av.chunks(a1.max(1)).take(a0) {
            for rb in bv.chunks(b1.max(1)).take(b0) {
                for &x in ra {
                    data.extend(rb.iter().map(|&y| T::left(x).mul_(T::right(y))));
                }
            }
        }
        return NdArray::from_vec(data, &shape);
    }
    let (ca, cb) = (
        crate::ndarray::c_strides_of(&sa),
        crate::ndarray::c_strides_of(&sb),
    );
    Ok(NdArray::from_fn(&shape, |ix| {
        let (mut ia, mut ib) = (0, 0);
        for d in 0..nd {
            ia += (ix[d] / sb[d]) * usize::try_from(ca[d]).unwrap_or(0);
            ib += (ix[d] % sb[d]) * usize::try_from(cb[d]).unwrap_or(0);
        }
        T::left(av[ia]).mul_(T::right(bv[ib]))
    }))
}

/// Which axes [`tensordot`] sums over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Axes {
    /// The last `n` axes of `a` and the first `n` of `b`.
    Last(usize),
    /// These axes of `a` and these axes of `b`, in pairs.
    Pairs(Vec<isize>, Vec<isize>),
}

/// `numpy.tensordot(a, b, axes)`: the sum product over the given axes.
///
/// # Errors
/// `ValueError` if the summed axes differ in length; `AxisError`.
pub fn tensordot<T: ResultType<U>, U: Copy>(
    a: &NdArray<T>,
    b: &NdArray<U>,
    axes: &Axes,
) -> Result<NdArray<T::Out>>
where
    T::Out: Number,
{
    let (a, b) = common(a, b);
    let (ax_a, ax_b): (Vec<usize>, Vec<usize>) = match axes {
        Axes::Last(n) => {
            if *n > a.ndim() || *n > b.ndim() {
                return Err(NumError::value("shape-mismatch for sum"));
            }
            ((a.ndim() - n..a.ndim()).collect(), (0..*n).collect())
        }
        Axes::Pairs(pa, pb) => {
            if pa.len() != pb.len() {
                return Err(NumError::value("shape-mismatch for sum"));
            }
            (
                pa.iter()
                    .map(|&x| crate::ndarray::normalize_axis_public(x, a.ndim()))
                    .collect::<Result<_>>()?,
                pb.iter()
                    .map(|&x| crate::ndarray::normalize_axis_public(x, b.ndim()))
                    .collect::<Result<_>>()?,
            )
        }
    };
    if ax_a
        .iter()
        .zip(&ax_b)
        .any(|(&x, &y)| a.shape()[x] != b.shape()[y])
    {
        return Err(NumError::value("shape-mismatch for sum"));
    }
    let free_a: Vec<usize> = (0..a.ndim()).filter(|d| !ax_a.contains(d)).collect();
    let free_b: Vec<usize> = (0..b.ndim()).filter(|d| !ax_b.contains(d)).collect();
    let to_i = |v: &[usize]| {
        v.iter()
            .map(|&x| isize::try_from(x).unwrap_or(0))
            .collect::<Vec<_>>()
    };
    let perm_a: Vec<usize> = free_a.iter().chain(&ax_a).copied().collect();
    let perm_b: Vec<usize> = ax_b.iter().chain(&free_b).copied().collect();
    let (ta, tb) = (
        a.transpose(Some(&to_i(&perm_a)))?,
        b.transpose(Some(&to_i(&perm_b)))?,
    );
    let k: usize = ax_a.iter().map(|&x| a.shape()[x]).product();
    let (fa, fb): (usize, usize) = (
        free_a.iter().map(|&x| a.shape()[x]).product(),
        free_b.iter().map(|&x| b.shape()[x]).product(),
    );
    let prod = matmul(
        &ta.reshape(&[
            isize::try_from(fa).unwrap_or(0),
            isize::try_from(k).unwrap_or(0),
        ])?,
        &tb.reshape(&[
            isize::try_from(k).unwrap_or(0),
            isize::try_from(fb).unwrap_or(0),
        ])?,
    )?;
    let mut shape: Vec<usize> = free_a.iter().map(|&x| a.shape()[x]).collect();
    shape.extend(free_b.iter().map(|&x| b.shape()[x]));
    prod.reshape(
        &shape
            .iter()
            .map(|&x| isize::try_from(x).unwrap_or(0))
            .collect::<Vec<_>>(),
    )
}

/// `numpy.trace(a, offset, axis1, axis2)`: the sum along a diagonal of the plane of two axes.
///
/// # Errors
/// `ValueError` for fewer than two dimensions; `AxisError`.
pub fn trace<T: Clone + Arith + Zero>(
    a: &NdArray<T>,
    offset: isize,
    axis1: isize,
    axis2: isize,
) -> Result<NdArray<T>> {
    let diag = a.diagonal_axes(offset, axis1, axis2)?;
    diag.reduce_with(Some(-1), T::zero(), |acc, x| acc.add_(x))
}

#[cfg(test)]
mod kron_tests {
    use super::*;

    /// The Kronecker product by the definition, element by element.
    fn naive(a: &NdArray<i64>, b: &NdArray<i64>) -> Vec<i64> {
        let nd = a.ndim().max(b.ndim());
        let pad = |s: &[usize]| {
            let mut v = vec![1; nd - s.len()];
            v.extend_from_slice(s);
            v
        };
        let (sa, sb) = (pad(a.shape()), pad(b.shape()));
        let shape: Vec<usize> = sa.iter().zip(&sb).map(|(x, y)| x * y).collect();
        let (av, bv) = (a.to_vec(), b.to_vec());
        let total: usize = shape.iter().product();
        (0..total)
            .map(|flat| {
                let (mut rest, mut ia, mut ib, mut stride_a, mut stride_b) = (flat, 0, 0, 1, 1);
                for d in (0..nd).rev() {
                    let i = rest % shape[d];
                    rest /= shape[d];
                    ia += (i / sb[d]) * stride_a;
                    ib += (i % sb[d]) * stride_b;
                    stride_a *= sa[d];
                    stride_b *= sb[d];
                }
                av[ia] * bv[ib]
            })
            .collect()
    }

    #[test]
    fn kron_of_every_dimension() {
        let make = |shape: &[usize], k: i64| {
            let n: usize = shape.iter().product();
            NdArray::from_vec((0..n as i64).map(|i| i * k - 7).collect(), shape).unwrap()
        };
        let cases: [(&[usize], &[usize]); 9] = [
            (&[3], &[4]),
            (&[1], &[5]),
            (&[2, 3], &[3, 2]),
            (&[1, 4], &[4, 1]),
            (&[2, 2], &[5]),
            (&[3], &[2, 2]),
            (&[2, 2, 2], &[2, 3]),
            (&[0, 3], &[2, 2]),
            (&[2, 2], &[2, 0]),
        ];
        for (sa, sb) in cases {
            let (a, b) = (make(sa, 3), make(sb, 5));
            let got = kron(&a, &b).unwrap();
            let nd = sa.len().max(sb.len());
            let want_shape: Vec<usize> = (0..nd)
                .map(|d| {
                    let x = if d + sa.len() >= nd {
                        sa[d + sa.len() - nd]
                    } else {
                        1
                    };
                    let y = if d + sb.len() >= nd {
                        sb[d + sb.len() - nd]
                    } else {
                        1
                    };
                    x * y
                })
                .collect();
            assert_eq!(got.shape(), want_shape, "{sa:?} x {sb:?}");
            assert_eq!(got.to_vec(), naive(&a, &b), "{sa:?} x {sb:?}");
        }
    }
}
