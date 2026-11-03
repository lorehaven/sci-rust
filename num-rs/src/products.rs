//! Products of arrays: `dot`, `matmul`, `inner`, `outer`, `vdot`, `vecdot`, `matvec`, `vecmat`, `kron`, `tensordot`, `trace`,
//! `einsum`.
//!
//! Sums run in index order; NumPy hands floating-point products to BLAS, which adds in another order, so results can differ
//! in the last digits.

use crate::error::{NumError, Result};
use crate::ndarray::{NdArray, broadcast_shapes};
use crate::promotion::{Arith, ResultType};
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

/// `numpy.dot(a, b)`: the sum product over the last axis of `a` and the second-to-last of `b` (the only one for a vector).
///
/// # Errors
/// `ValueError` if the shapes are not aligned.
pub fn dot<T: ResultType<U>, U: Copy>(a: &NdArray<T>, b: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Arith + Zero,
{
    let (a, b) = common(a, b);
    if a.ndim() == 0 || b.ndim() == 0 {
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
    let a_rows = a
        .size()
        .checked_div(k)
        .unwrap_or_else(|| a.shape()[..a.ndim() - 1].iter().product());
    let av = a.to_vec();
    let moved = b.moveaxis(&[isize::try_from(b_axis).unwrap_or(0)], &[0])?;
    let bv = moved.to_vec();
    let b_cols: usize = moved.shape()[1..].iter().product();
    let mut out = Vec::with_capacity(a_rows * b_cols);
    for i in 0..a_rows {
        let row = &av[i * k..(i + 1) * k];
        for j in 0..b_cols {
            out.push(dot_lane(row, (0..k).map(|l| bv[l * b_cols + j])));
        }
    }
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
    T::Out: Arith + Zero,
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
        let (am, bm) = (
            &av[t * n * k..(t + 1) * n * k],
            &bv[t * k * m..(t + 1) * k * m],
        );
        for i in 0..n {
            for j in 0..m {
                out.push(dot_lane(
                    &am[i * k..(i + 1) * k],
                    (0..k).map(|l| bm[l * m + j]),
                ));
            }
        }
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
    let (av, bv) = (a.to_vec(), b.to_vec());
    let (ra, rb) = (
        a.size().checked_div(ka).unwrap_or(0),
        b.size().checked_div(kb).unwrap_or(0),
    );
    let mut out = Vec::with_capacity(ra * rb);
    for i in 0..ra {
        for j in 0..rb {
            out.push(dot_lane(
                &av[i * ka..(i + 1) * ka],
                bv[j * kb..(j + 1) * kb].iter().copied(),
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
    let out = av
        .iter()
        .flat_map(|&x| bv.iter().map(move |&y| T::left(x).mul_(T::right(y))))
        .collect();
    NdArray::from_vec(out, &[av.len(), bv.len()])
}

/// `numpy.vdot(a, b)`: the dot product of the flattened arrays (real arrays; NumPy conjugates the first for complex).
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
    let av: Vec<T::Out> = a.to_vec().into_iter().map(T::left).collect();
    let total = dot_lane(&av, b.to_vec().into_iter().map(T::right));
    NdArray::from_vec(vec![total], &[])
}

/// `numpy.vecdot(x1, x2, axis)`: the sum product along `axis`, the rest broadcast.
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
            dot_lane(
                &av[t * k..(t + 1) * k],
                bv[t * k..(t + 1) * k].iter().copied(),
            )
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
    T::Out: Arith + Zero,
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
    T::Out: Arith + Zero,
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
    T::Out: Arith + Zero,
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

/// A parsed operand of [`einsum`].
struct Term {
    labels: Vec<u32>,
}

fn parse_term(
    text: &str,
    ndim: usize,
    ellipsis_labels: &mut Vec<u32>,
    operand: usize,
) -> Result<Term> {
    let mut labels = Vec::new();
    let mut rest = text;
    let mut seen_ellipsis = false;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("...") {
            if seen_ellipsis {
                return Err(NumError::value(
                    "einstein sum subscripts string contains a '.' that is not part of an ellipsis ('...')",
                ));
            }
            seen_ellipsis = true;
            let explicit = text.replace("...", "").chars().count();
            let n = ndim.checked_sub(explicit).ok_or_else(|| {
                NumError::value(
                    "einstein sum subscripts string contains too many subscripts for operand",
                )
            })?;
            // ellipsis dimensions align from the right: the last `n` of the shared ellipsis labels
            while ellipsis_labels.len() < n {
                ellipsis_labels.insert(
                    0,
                    0x1_0000 + u32::try_from(ellipsis_labels.len()).unwrap_or(0),
                );
            }
            labels.extend(ellipsis_labels[ellipsis_labels.len() - n..].iter().copied());
            rest = r;
        } else {
            let c = rest.chars().next().unwrap_or(' ');
            if !c.is_ascii_alphabetic() {
                return Err(NumError::value(format!(
                    "invalid subscript '{c}' in einstein sum subscripts string, subscripts must be letters"
                )));
            }
            labels.push(c as u32);
            rest = &rest[c.len_utf8()..];
        }
    }
    if labels.len() != ndim {
        return Err(NumError::value(format!(
            "einstein sum subscripts string contains too {} subscripts for operand {operand}",
            if labels.len() > ndim { "many" } else { "few" }
        )));
    }
    Ok(Term { labels })
}

/// `numpy.einsum(subscripts, *operands)`: Einstein summation, `"ij,jk->ik"`, with implicit output (`"ij,jk"`) and `...`.
///
/// # Errors
/// `ValueError` for subscripts that do not fit the operands or dimensions that do not match.
pub fn einsum<T: Copy + Arith + Zero>(
    subscripts: &str,
    operands: &[&NdArray<T>],
) -> Result<NdArray<T>> {
    let text: String = subscripts.chars().filter(|c| !c.is_whitespace()).collect();
    let (lhs, rhs) = match text.split_once("->") {
        Some((l, r)) => (l.to_string(), Some(r.to_string())),
        None => (text.clone(), None),
    };
    let parts: Vec<&str> = lhs.split(',').collect();
    if parts.len() != operands.len() {
        return Err(NumError::value(if parts.len() > operands.len() {
            "more operands provided to einstein sum function than specified in the subscripts string"
        } else {
            "fewer operands provided to einstein sum function than specified in the subscripts string"
        }));
    }
    let mut ellipsis: Vec<u32> = Vec::new();
    let terms = parts
        .iter()
        .zip(operands)
        .enumerate()
        .map(|(k, (t, a))| parse_term(t, a.ndim(), &mut ellipsis, k))
        .collect::<Result<Vec<_>>>()?;
    // the ellipsis labels are shared; a term with fewer ellipsis dims uses the rightmost ones (already so)
    let out_labels: Vec<u32> = match rhs {
        Some(r) => {
            let mut labels = Vec::new();
            let mut rest = r.as_str();
            while !rest.is_empty() {
                if let Some(x) = rest.strip_prefix("...") {
                    labels.extend(ellipsis.iter().copied());
                    rest = x;
                } else {
                    let c = rest.chars().next().unwrap_or(' ');
                    if !c.is_ascii_alphabetic() {
                        return Err(NumError::value(format!(
                            "invalid subscript '{c}' in einstein sum subscripts string"
                        )));
                    }
                    if labels.contains(&(c as u32)) {
                        return Err(NumError::value(format!(
                            "einstein sum subscripts string includes output subscript '{c}' multiple times"
                        )));
                    }
                    if !terms.iter().any(|t| t.labels.contains(&(c as u32))) {
                        return Err(NumError::value(format!(
                            "einstein sum subscripts string included output subscript '{c}' which never appeared in an input"
                        )));
                    }
                    labels.push(c as u32);
                    rest = &rest[c.len_utf8()..];
                }
            }
            labels
        }
        None => {
            let mut once: Vec<u32> = terms
                .iter()
                .flat_map(|t| t.labels.iter().copied())
                .filter(|&l| l < 0x1_0000)
                .filter(|&l| {
                    terms
                        .iter()
                        .map(|t| t.labels.iter().filter(|&&x| x == l).count())
                        .sum::<usize>()
                        == 1
                })
                .collect();
            once.sort_unstable();
            let mut labels = ellipsis.clone();
            labels.extend(once);
            labels
        }
    };
    // sizes of every label (1 broadcasts)
    let mut all: Vec<u32> = terms
        .iter()
        .flat_map(|t| t.labels.iter().copied())
        .collect();
    all.sort_unstable();
    all.dedup();
    let mut size = std::collections::BTreeMap::new();
    for (term, a) in terms.iter().zip(operands) {
        for (&l, &n) in term.labels.iter().zip(a.shape()) {
            let e = size.entry(l).or_insert(n);
            if *e == 1 {
                *e = n;
            } else if n != 1 && n != *e {
                return Err(NumError::value(format!(
                    "operands could not be broadcast together with remapped shapes [original->remapped]: dimension {n} does not match {}",
                    *e
                )));
            }
        }
    }
    let sum_labels: Vec<u32> = all
        .iter()
        .copied()
        .filter(|l| !out_labels.contains(l))
        .collect();
    let out_shape: Vec<usize> = out_labels.iter().map(|l| size[l]).collect();
    let data: Vec<Vec<T>> = operands.iter().map(|a| a.to_vec()).collect();
    let strides: Vec<Vec<usize>> = operands
        .iter()
        .map(|a| {
            crate::ndarray::c_strides_of(a.shape())
                .iter()
                .map(|&s| usize::try_from(s).unwrap_or(0))
                .collect()
        })
        .collect();
    let mut index: std::collections::BTreeMap<u32, usize> = all.iter().map(|&l| (l, 0)).collect();
    let sum_sizes: Vec<usize> = sum_labels.iter().map(|l| size[l]).collect();
    let sum_count: usize = sum_sizes.iter().product();
    let mut produced = Vec::with_capacity(out_shape.iter().product());
    let total_out: usize = out_shape.iter().product();
    for flat in 0..total_out {
        let mut rest = flat;
        for (l, &n) in out_labels.iter().zip(&out_shape).rev() {
            index.insert(*l, rest % n);
            rest /= n;
        }
        let mut acc = T::zero();
        for s in 0..sum_count {
            let mut r = s;
            for (l, &n) in sum_labels.iter().zip(&sum_sizes).rev() {
                index.insert(*l, r % n);
                r /= n;
            }
            let mut product: Option<T> = None;
            for (t, term) in terms.iter().enumerate() {
                let at: usize = term
                    .labels
                    .iter()
                    .zip(operands[t].shape())
                    .zip(&strides[t])
                    .map(|((l, &n), &st)| if n == 1 { 0 } else { index[l] * st })
                    .sum();
                let v = data[t][at];
                product = Some(product.map_or(v, |p| p.mul_(v)));
            }
            acc = acc.add_(product.unwrap_or_else(T::zero));
        }
        produced.push(acc);
    }
    NdArray::from_vec(produced, &out_shape)
}

/// `numpy.einsum_path(subscripts, *operands)`: the order of contractions. Here always pairwise from the left
/// (`['einsum_path', (0, 1), (0, 1)]`): no search for a cheaper order.
///
/// # Errors
/// `ValueError` if the subscripts do not match the operands.
pub fn einsum_path<T: Copy + Arith + Zero>(
    subscripts: &str,
    operands: &[&NdArray<T>],
) -> Result<Vec<Vec<usize>>> {
    einsum(subscripts, operands)?;
    Ok(if operands.len() <= 1 {
        vec![vec![0]]
    } else {
        vec![vec![0, 1]; operands.len() - 1]
    })
}
