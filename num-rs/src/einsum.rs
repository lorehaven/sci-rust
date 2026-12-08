//! `numpy.einsum` and `numpy.einsum_path`.
//!
//! The subscripts are normalised as NumPy does (spaces dropped, `...` replaced by letters no term uses, an implicit output
//! made of the labels that occur once, in alphabetical order). Contractions of two operands that are plain matrix products
//! go to the blocked matrix product; the rest run as one loop nest over all labels.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;
use crate::products::{Axes, dot_unrolled, gemm, tensordot};
use crate::promotion::{Arith, Number};
use num_core::Zero;

const SYMBOLS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The subscripts of an `einsum` call after NumPy's normalisation.
struct Parsed {
    inputs: Vec<Vec<char>>,
    output: Vec<char>,
}

fn parse(subscripts: &str, ndims: &[usize]) -> Result<Parsed> {
    let mut text: String = subscripts.chars().filter(|c| *c != ' ').collect();
    if let Some(bad) = text
        .chars()
        .find(|c| !".,->".contains(*c) && !SYMBOLS.contains(*c))
    {
        return Err(NumError::value(format!(
            "Character {bad} is not a valid symbol."
        )));
    }
    if (text.contains('-') || text.contains('>'))
        && (text.matches('-').count() > 1
            || text.matches('>').count() > 1
            || text.matches("->").count() != 1)
    {
        return Err(NumError::value("Subscripts can only contain one '->'."));
    }
    if text.contains('.') {
        let used: BTreeSet<char> = text.chars().filter(|c| !".,->".contains(*c)).collect();
        let unused: Vec<char> = SYMBOLS.chars().filter(|c| !used.contains(c)).collect();
        let (input_part, output_part) = match text.split_once("->") {
            Some((i, o)) => (i.to_string(), Some(o.to_string())),
            None => (text.clone(), None),
        };
        let mut terms: Vec<String> = input_part.split(',').map(ToString::to_string).collect();
        let mut longest = 0;
        for (n, term) in terms.iter_mut().enumerate() {
            if term.contains('.') {
                if term.matches('.').count() != 3 || term.matches("...").count() != 1 {
                    return Err(NumError::value("Invalid Ellipses."));
                }
                let dims = ndims.get(n).copied().unwrap_or(0);
                let explicit = term.chars().count() - 3;
                let count = if dims == 0 {
                    0
                } else {
                    dims.max(1) as isize - explicit as isize
                };
                if count < 0 {
                    return Err(NumError::value("Ellipses lengths do not match."));
                }
                longest = longest.max(usize::try_from(count).unwrap_or(0));
                let letters: String = unused[unused.len() - usize::try_from(count).unwrap_or(0)..]
                    .iter()
                    .collect();
                *term = term.replace("...", &letters);
            }
        }
        let out_ellipse: String = unused[unused.len() - longest..].iter().collect();
        text = terms.join(",");
        match output_part {
            Some(o) => text = format!("{text}->{}", o.replace("...", &out_ellipse)),
            None => {
                let flat: String = text.replace(',', "");
                let once: BTreeSet<char> = flat
                    .chars()
                    .filter(|c| flat.matches(*c).count() == 1)
                    .collect();
                let normal: String = once.iter().filter(|c| !out_ellipse.contains(**c)).collect();
                text = format!("{text}->{out_ellipse}{normal}");
            }
        }
    }
    let (input_text, output_text) = match text.split_once("->") {
        Some((i, o)) => (i.to_string(), o.to_string()),
        None => {
            let flat: String = text.replace(',', "");
            let once: BTreeSet<char> = flat
                .chars()
                .filter(|c| flat.matches(*c).count() == 1)
                .collect();
            (text.clone(), once.into_iter().collect())
        }
    };
    for c in output_text.chars() {
        if output_text.matches(c).count() != 1 {
            return Err(NumError::value(format!(
                "Output character {c} appeared more than once in the output."
            )));
        }
        if !input_text.contains(c) {
            return Err(NumError::value(format!(
                "Output character {c} did not appear in the input"
            )));
        }
    }
    let inputs: Vec<Vec<char>> = input_text.split(',').map(|t| t.chars().collect()).collect();
    if inputs.len() != ndims.len() {
        return Err(NumError::value(
            "Number of einsum subscripts must be equal to the number of operands.",
        ));
    }
    Ok(Parsed {
        inputs,
        output: output_text.chars().collect(),
    })
}

/// The size of every label (a size of one broadcasts).
fn label_sizes(inputs: &[Vec<char>], shapes: &[&[usize]]) -> Result<BTreeMap<char, usize>> {
    let mut size: BTreeMap<char, usize> = BTreeMap::new();
    for (n, (term, shape)) in inputs.iter().zip(shapes).enumerate() {
        if term.len() != shape.len() {
            return Err(NumError::value(format!(
                "Einstein sum subscript {} does not contain the correct number of indices for operand {n}.",
                term.iter().collect::<String>()
            )));
        }
        for (&c, &dim) in term.iter().zip(*shape) {
            let e = size.entry(c).or_insert(dim);
            if *e == 1 {
                *e = dim;
            } else if dim != 1 && dim != *e {
                return Err(NumError::value(format!(
                    "Size of label '{c}' for operand {n} ({e}) does not match previous terms ({dim})."
                )));
            }
        }
    }
    Ok(size)
}

/// `len` elements of `d` from `start`, `stride` apart, added in order. Not inlined: inside `contract_loops` the compiler
/// turns this loop into code six times slower (2.2 µs against 0.4 µs for the 1000 elements of a trace).
#[inline(never)]
fn strided_sum<T: Copy + Arith + Zero>(d: &[T], start: usize, len: usize, stride: usize) -> T {
    let mut acc = T::zero();
    for k in 0..len {
        acc = acc.add_(d[start + k * stride]);
    }
    acc
}

/// `acc` plus the sum, in order, of the products of two strided runs of `len` elements.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn strided_dot<T: Copy + Arith>(
    mut acc: T,
    a: &[T],
    a0: usize,
    sa: usize,
    b: &[T],
    b0: usize,
    sb: usize,
    len: usize,
) -> T {
    if sa == 1 && sb == 1 {
        for (&x, &y) in a[a0..a0 + len].iter().zip(&b[b0..b0 + len]) {
            acc = acc.add_(x.mul_(y));
        }
    } else {
        for k in 0..len {
            acc = acc.add_(a[a0 + k * sa].mul_(b[b0 + k * sb]));
        }
    }
    acc
}

/// One loop nest over the labels: for every output position, the sum over the other labels of the product of the operands.
fn contract_loops<T: Copy + Arith + Zero>(
    inputs: &[Vec<char>],
    output: &[char],
    operands: &[&NdArray<T>],
) -> Result<NdArray<T>> {
    let shapes: Vec<&[usize]> = operands.iter().map(|a| a.shape()).collect();
    let size = label_sizes(inputs, &shapes)?;
    let all: BTreeSet<char> = inputs.iter().flatten().copied().collect();
    let sum_labels: Vec<char> = all
        .iter()
        .copied()
        .filter(|l| !output.contains(l))
        .collect();
    let data: Vec<_> = operands.iter().map(|a| a.c_data()).collect();
    // stride of each label in each operand (zero where it is absent or broadcast)
    let strides_of = |label: char| -> Vec<usize> {
        inputs
            .iter()
            .zip(operands)
            .map(|(term, a)| {
                let cs = crate::ndarray::c_strides_of(a.shape());
                term.iter()
                    .enumerate()
                    .filter(|&(_, &c)| c == label)
                    .map(|(p, _)| {
                        if a.shape()[p] == 1 {
                            0
                        } else {
                            usize::try_from(cs[p]).unwrap_or(0)
                        }
                    })
                    .sum()
            })
            .collect()
    };
    let out_dims: Vec<(usize, Vec<usize>)> =
        output.iter().map(|&l| (size[&l], strides_of(l))).collect();
    let sum_dims: Vec<(usize, Vec<usize>)> = sum_labels
        .iter()
        .map(|&l| (size[&l], strides_of(l)))
        .collect();
    let out_shape: Vec<usize> = out_dims.iter().map(|d| d.0).collect();
    let total_out: usize = out_shape.iter().product();
    let nops = operands.len();
    let mut result = Vec::with_capacity(total_out);
    let mut out_idx = vec![0_usize; out_dims.len()];
    let mut out_off = vec![0_usize; nops];
    // the innermost summed label runs as a tight loop, the others (outer) by carry; the order of the additions is the
    // one of the plain nested loops, last label fastest
    let (inner_n, inner_st): (usize, &[usize]) = sum_dims
        .last()
        .map_or((1, &[][..]), |d| (d.0, d.1.as_slice()));
    let outer = &sum_dims[..sum_dims.len().saturating_sub(1)];
    let total_outer: usize = outer.iter().map(|d| d.0).product();
    let mut sum_idx = vec![0_usize; outer.len()];
    let mut off = vec![0_usize; nops];
    for _ in 0..total_out {
        let mut acc = T::zero();
        if sum_dims.is_empty() {
            // no summed label (an outer product, an elementwise product): the product at this position
            let mut product = data[0][out_off[0]];
            for t in 1..nops {
                product = product.mul_(data[t][out_off[t]]);
            }
            acc = product;
        } else if nops == 1 && sum_dims.len() == 1 {
            // one operand, one summed label (a trace, a row sum): a strided loop, in the same order of additions
            acc = strided_sum(&data[0], out_off[0], sum_dims[0].0, sum_dims[0].1[0]);
        } else {
            sum_idx.fill(0);
            off.copy_from_slice(&out_off);
            for _ in 0..total_outer {
                if nops == 2 {
                    acc = strided_dot(
                        acc,
                        &data[0],
                        off[0],
                        inner_st[0],
                        &data[1],
                        off[1],
                        inner_st[1],
                        inner_n,
                    );
                } else {
                    for k in 0..inner_n {
                        let mut product = data[0][off[0] + k * inner_st[0]];
                        for t in 1..nops {
                            product = product.mul_(data[t][off[t] + k * inner_st[t]]);
                        }
                        acc = acc.add_(product);
                    }
                }
                for d in (0..outer.len()).rev() {
                    sum_idx[d] += 1;
                    for (o, st) in off.iter_mut().zip(&outer[d].1) {
                        *o += st;
                    }
                    if sum_idx[d] < outer[d].0 {
                        break;
                    }
                    for (o, st) in off.iter_mut().zip(&outer[d].1) {
                        *o -= st * outer[d].0;
                    }
                    sum_idx[d] = 0;
                }
            }
        }
        result.push(acc);
        for d in (0..out_dims.len()).rev() {
            out_idx[d] += 1;
            for (o, st) in out_off.iter_mut().zip(&out_dims[d].1) {
                *o += st;
            }
            if out_idx[d] < out_dims[d].0 {
                break;
            }
            for (o, st) in out_off.iter_mut().zip(&out_dims[d].1) {
                *o -= st * out_dims[d].0;
            }
            out_idx[d] = 0;
        }
    }
    NdArray::from_vec(result, &out_shape)
}

/// `acc[j] += row[j]`, row after row: the additions of each column are in row order, as in the plain loops.
#[inline(never)]
fn add_into<T: Copy + Arith>(acc: &mut [T], row: &[T]) {
    for (o, &x) in acc.iter_mut().zip(row) {
        *o = o.add_(x);
    }
}

/// `out` extended by `x * y` for every `y`, for a fixed `x` (a row of an outer product).
#[inline(never)]
fn scaled_row<T: Copy + Arith>(out: &mut Vec<T>, x: T, ys: &[T]) {
    out.extend(ys.iter().map(|&y| x.mul_(y)));
}

/// The shapes that have a direct kernel and need no loop nest, copy or transpose: a dot product `i,i->`, an outer
/// product `i,j->ij`, a matrix times a vector `ij,j->i`, a column sum `ij->j`. `None` for everything else.
fn contract_direct<T: Copy + Arith + Number>(
    inputs: &[Vec<char>],
    output: &[char],
    operands: &[&NdArray<T>],
) -> Option<Result<NdArray<T>>> {
    // a term that does not name every axis of its operand is an error for the general path to report
    if inputs
        .iter()
        .zip(operands)
        .any(|(t, a)| t.len() != a.ndim())
    {
        return None;
    }
    match (inputs, operands) {
        ([t], [a]) if t.len() == 2 && t[0] != t[1] && output == [t[1]] => {
            let (rows, cols) = (a.shape()[0], a.shape()[1]);
            let data = a.c_data();
            let mut acc = vec![T::zero(); cols];
            for r in 0..rows {
                add_into(&mut acc, &data[r * cols..(r + 1) * cols]);
            }
            Some(NdArray::from_vec(acc, &[cols]))
        }
        ([ta, tb], [a, b]) if ta.len() == 1 && tb.len() == 1 => {
            let (ad, bd) = (a.c_data(), b.c_data());
            if ta == tb && output.is_empty() && a.shape() == b.shape() {
                return Some(NdArray::from_vec(vec![dot_unrolled(&ad, &bd)], &[]));
            }
            if ta != tb && output.len() == 2 {
                let mut out = Vec::with_capacity(ad.len() * bd.len());
                if output == [ta[0], tb[0]] {
                    for &x in ad.iter() {
                        scaled_row(&mut out, x, &bd);
                    }
                    return Some(NdArray::from_vec(out, &[ad.len(), bd.len()]));
                }
                if output == [tb[0], ta[0]] {
                    for &y in bd.iter() {
                        out.extend(ad.iter().map(|&x| x.mul_(y)));
                    }
                    return Some(NdArray::from_vec(out, &[bd.len(), ad.len()]));
                }
            }
            None
        }
        ([ta, tb], [a, b])
            if ta.len() == 2
                && tb.len() == 1
                && ta[0] != ta[1]
                && tb[0] == ta[1]
                && output == [ta[0]]
                && a.shape()[1] == b.shape()[0] =>
        {
            let (n, k) = (a.shape()[0], a.shape()[1]);
            let (ad, bd) = (a.c_data(), b.c_data());
            Some(NdArray::from_vec(gemm(&ad, &bd, n, k, 1), &[n]))
        }
        _ => None,
    }
}

/// Two operands that are a plain matrix product (each label once per term, shared labels summed, no broadcasting) go to
/// `tensordot`, which uses the blocked, threaded kernel.
fn contract<T: Copy + Arith + Number>(
    inputs: &[Vec<char>],
    output: &[char],
    operands: &[&NdArray<T>],
) -> Result<NdArray<T>> {
    if let Some(done) = contract_direct(inputs, output, operands) {
        return done;
    }
    if let ([ta, tb], [a, b]) = (inputs, operands) {
        let unique = |t: &[char]| t.iter().collect::<BTreeSet<_>>().len() == t.len();
        let no_broadcast = a.shape().iter().chain(b.shape()).all(|&n| n != 1);
        let shared: Vec<char> = ta.iter().copied().filter(|c| tb.contains(c)).collect();
        let free_a: Vec<char> = ta.iter().copied().filter(|c| !tb.contains(c)).collect();
        let free_b: Vec<char> = tb.iter().copied().filter(|c| !ta.contains(c)).collect();
        let contracted = shared.iter().all(|c| !output.contains(c));
        let mut free: Vec<char> = free_a.clone();
        free.extend(&free_b);
        let covers = output.len() == free.len() && output.iter().all(|c| free.contains(c));
        if unique(ta) && unique(tb) && no_broadcast && contracted && covers && !shared.is_empty() {
            let pos = |t: &[char], c: char| {
                isize::try_from(t.iter().position(|&x| x == c).unwrap_or(0)).unwrap_or(0)
            };
            let axes = Axes::Pairs(
                shared.iter().map(|&c| pos(ta, c)).collect(),
                shared.iter().map(|&c| pos(tb, c)).collect(),
            );
            let product = tensordot(*a, *b, &axes)?;
            let order: Vec<isize> = output
                .iter()
                .map(|c| {
                    isize::try_from(free.iter().position(|x| x == c).unwrap_or(0)).unwrap_or(0)
                })
                .collect();
            return if product.ndim() == 0 {
                Ok(product)
            } else {
                Ok(product.transpose(Some(&order))?.copy())
            };
        }
    }
    contract_loops(inputs, output, operands)
}

/// `numpy.einsum(subscripts, *operands)`: Einstein summation, `"ij,jk->ik"`, with implicit output (`"ij,jk"`) and `...`.
///
/// # Errors
/// `ValueError` for subscripts that do not fit the operands or dimensions that do not match.
pub fn einsum<T: Copy + Arith + Number>(
    subscripts: &str,
    operands: &[&NdArray<T>],
) -> Result<NdArray<T>> {
    let ndims: Vec<usize> = operands.iter().map(|a| a.ndim()).collect();
    let parsed = parse(subscripts, &ndims)?;
    contract(&parsed.inputs, &parsed.output, operands)
}

/// `numpy.einsum(subscripts, *operands, optimize=True)`: the contractions run two operands at a time in the order
/// [`einsum_path`] finds, which is much cheaper than one loop over all labels for three or more operands.
///
/// # Errors
/// `ValueError` for subscripts that do not fit the operands or dimensions that do not match.
pub fn einsum_optimized<T: Copy + Arith + Number>(
    subscripts: &str,
    operands: &[&NdArray<T>],
) -> Result<NdArray<T>> {
    let ndims: Vec<usize> = operands.iter().map(|a| a.ndim()).collect();
    let parsed = parse(subscripts, &ndims)?;
    let shapes: Vec<&[usize]> = operands.iter().map(|a| a.shape()).collect();
    let plan = plan_path(&parsed, &shapes, Optimize::Greedy, None)?;
    let mut inputs = parsed.inputs.clone();
    let mut arrays: Vec<NdArray<T>> = operands.iter().map(|a| (*a).view()).collect();
    for step in &plan.contractions {
        let mut chosen_terms = Vec::new();
        let mut chosen_arrays = Vec::new();
        for &p in &step.positions {
            chosen_terms.push(inputs.remove(p));
            chosen_arrays.push(arrays.remove(p));
        }
        chosen_terms.reverse();
        chosen_arrays.reverse();
        let result_labels: Vec<char> = step.result.chars().collect();
        let refs: Vec<&NdArray<T>> = chosen_arrays.iter().collect();
        let out = contract(&chosen_terms, &result_labels, &refs)?;
        inputs.push(result_labels);
        arrays.push(out);
    }
    arrays.pop().ok_or_else(|| NumError::value("no result"))
}

// ------------------------------------------------------------------------------------------------------------------
// einsum_path

/// How [`einsum_path_with`] looks for an order of contractions (`optimize=` in NumPy).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Optimize {
    /// One contraction of everything.
    Off,
    /// Repeatedly contract the pair that removes the most (the default).
    Greedy,
    /// Try every order; exponential in the number of operands.
    Optimal,
    /// Use this path.
    Explicit(Vec<Vec<usize>>),
}

/// One step of an `einsum_path`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contraction {
    /// The positions (in the list of operands left at that step) of the operands contracted.
    pub positions: Vec<usize>,
    /// The subscripts of the step, `"jk,ij->ik"`.
    pub subscripts: String,
    /// What is left to contract after the step, `"ik->ik"`.
    pub remaining: String,
    result: String,
}

/// What [`einsum_path_with`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct EinsumPath {
    /// The path, as the positions contracted at each step.
    pub path: Vec<Vec<usize>>,
    /// The steps with their subscripts.
    pub contractions: Vec<Contraction>,
    /// NumPy's text report.
    pub report: String,
}

type Set = BTreeSet<char>;

fn size_of(indices: &Set, sizes: &BTreeMap<char, usize>) -> usize {
    indices.iter().map(|c| sizes[c]).product()
}

fn flops(indices: &Set, inner: bool, terms: usize, sizes: &BTreeMap<char, usize>) -> usize {
    let mut factor = terms.saturating_sub(1).max(1);
    if inner {
        factor += 1;
    }
    size_of(indices, sizes) * factor
}

/// `(result, remaining sets, removed, contracted)` of contracting the terms at `positions`.
fn find_contraction(
    positions: &[usize],
    input_sets: &[Set],
    output: &Set,
) -> (Set, Vec<Set>, Set, Set) {
    let mut contract = Set::new();
    let mut remain = output.clone();
    let mut remaining = Vec::new();
    for (i, s) in input_sets.iter().enumerate() {
        if positions.contains(&i) {
            contract.extend(s.iter().copied());
        } else {
            remaining.push(s.clone());
            remain.extend(s.iter().copied());
        }
    }
    let result: Set = remain.intersection(&contract).copied().collect();
    let removed: Set = contract.difference(&result).copied().collect();
    remaining.push(result.clone());
    (result, remaining, removed, contract)
}

fn pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .collect()
}

fn optimal_path(
    input_sets: &[Set],
    output: &Set,
    sizes: &BTreeMap<char, usize>,
    limit: usize,
) -> Vec<Vec<usize>> {
    type Partial = (usize, Vec<Vec<usize>>, Vec<Set>);
    let mut full: Vec<Partial> = vec![(0, Vec::new(), input_sets.to_vec())];
    for iteration in 0..input_sets.len() - 1 {
        let mut next: Vec<Partial> = Vec::new();
        for (cost, positions, remaining) in &full {
            for (x, y) in pairs(input_sets.len() - iteration) {
                let (result, new_sets, removed, contract) =
                    find_contraction(&[x, y], remaining, output);
                if size_of(&result, sizes) > limit {
                    continue;
                }
                let total = cost + flops(&contract, !removed.is_empty(), 2, sizes);
                let mut path = positions.clone();
                path.push(vec![x, y]);
                next.push((total, path, new_sets));
            }
        }
        if next.is_empty() {
            let mut path = full
                .iter()
                .min_by_key(|r| r.0)
                .map(|r| r.1.clone())
                .unwrap_or_default();
            path.push((0..input_sets.len() - iteration).collect());
            return path;
        }
        full = next;
    }
    full.iter()
        .min_by_key(|r| r.0)
        .map(|r| r.1.clone())
        .unwrap_or_else(|| vec![(0..input_sets.len()).collect()])
}

type Candidate = ((isize, usize), (usize, usize), Vec<Set>);

#[allow(clippy::too_many_arguments)]
fn parse_possible(
    positions: (usize, usize),
    input_sets: &[Set],
    output: &Set,
    sizes: &BTreeMap<char, usize>,
    limit: usize,
    path_cost: usize,
    naive_cost: usize,
) -> Option<Candidate> {
    let (result, new_sets, removed, contract) =
        find_contraction(&[positions.0, positions.1], input_sets, output);
    let new_size = size_of(&result, sizes);
    if new_size > limit {
        return None;
    }
    let old: usize = [positions.0, positions.1]
        .iter()
        .map(|&p| size_of(&input_sets[p], sizes))
        .sum();
    let removed_size = isize::try_from(old).unwrap_or(0) - isize::try_from(new_size).unwrap_or(0);
    let cost = flops(&contract, !removed.is_empty(), 2, sizes);
    if path_cost + cost > naive_cost {
        return None;
    }
    Some(((-removed_size, cost), positions, new_sets))
}

fn update_other_results(results: Vec<Candidate>, best: &Candidate) -> Vec<Candidate> {
    let (bx, by) = best.1;
    let mut out = Vec::new();
    for (cost, (x, y), mut sets) in results {
        if [x, y].contains(&bx) || [x, y].contains(&by) {
            continue;
        }
        let idx_by = by - usize::from(by > x) - usize::from(by > y);
        sets.remove(idx_by);
        let idx_bx = bx - usize::from(bx > x) - usize::from(bx > y);
        sets.remove(idx_bx);
        let last = best.2.last().cloned().unwrap_or_default();
        let at = sets.len().saturating_sub(1);
        sets.insert(at, last);
        let modified = (
            x - usize::from(x > bx) - usize::from(x > by),
            y - usize::from(y > bx) - usize::from(y > by),
        );
        out.push((cost, modified, sets));
    }
    out
}

fn greedy_path(
    input_sets: &[Set],
    output: &Set,
    sizes: &BTreeMap<char, usize>,
    limit: usize,
) -> Vec<Vec<usize>> {
    match input_sets.len() {
        1 => return vec![vec![0]],
        2 => return vec![vec![0, 1]],
        _ => {}
    }
    let all: Vec<usize> = (0..input_sets.len()).collect();
    let (_, _, removed, contract) = find_contraction(&all, input_sets, output);
    let naive_cost = flops(&contract, !removed.is_empty(), input_sets.len(), sizes);
    let mut sets = input_sets.to_vec();
    let mut comb: Vec<(usize, usize)> = pairs(sets.len());
    let mut known: Vec<Candidate> = Vec::new();
    let (mut path_cost, mut path): (usize, Vec<Vec<usize>>) = (0, Vec::new());
    for _ in 0..input_sets.len() - 1 {
        for &(x, y) in &comb {
            if sets[x].is_disjoint(&sets[y]) {
                continue;
            }
            if let Some(c) =
                parse_possible((x, y), &sets, output, sizes, limit, path_cost, naive_cost)
            {
                known.push(c);
            }
        }
        if known.is_empty() {
            for (x, y) in pairs(sets.len()) {
                if let Some(c) =
                    parse_possible((x, y), &sets, output, sizes, limit, path_cost, naive_cost)
                {
                    known.push(c);
                }
            }
            if known.is_empty() {
                path.push((0..sets.len()).collect());
                break;
            }
        }
        let best_index =
            (0..known.len()).fold(0, |b, i| if known[i].0 < known[b].0 { i } else { b });
        let best = known[best_index].clone();
        known = update_other_results(known, &best);
        sets = best.2.clone();
        let new_pos = sets.len() - 1;
        comb = (0..new_pos).map(|i| (i, new_pos)).collect();
        path.push(vec![best.1.0, best.1.1]);
        path_cost += (best.0).1;
    }
    path
}

struct Plan {
    path: Vec<Vec<usize>>,
    contractions: Vec<Contraction>,
    cost_list: Vec<usize>,
    scale_list: Vec<usize>,
    size_list: Vec<usize>,
    naive_cost: usize,
    num_indices: usize,
    overall: String,
}

fn plan_path(
    parsed: &Parsed,
    shapes: &[&[usize]],
    optimize: Optimize,
    memory_limit: Option<usize>,
) -> Result<Plan> {
    let sizes = label_sizes(&parsed.inputs, shapes)?;
    let input_text: Vec<String> = parsed.inputs.iter().map(|t| t.iter().collect()).collect();
    let output_text: String = parsed.output.iter().collect();
    let mut input_sets: Vec<Set> = parsed
        .inputs
        .iter()
        .map(|t| t.iter().copied().collect())
        .collect();
    let output_set: Set = parsed.output.iter().copied().collect();
    let indices: Set = parsed.inputs.iter().flatten().copied().collect();
    let num_inputs = parsed.inputs.len();
    let max_size = input_text
        .iter()
        .map(String::as_str)
        .chain([output_text.as_str()])
        .map(|t| t.chars().map(|c| sizes[&c]).product::<usize>())
        .max()
        .unwrap_or(1);
    let limit = memory_limit.unwrap_or(max_size);
    let path: Vec<Vec<usize>> = match optimize {
        Optimize::Explicit(p) => p,
        _ if matches!(optimize, Optimize::Off)
            || num_inputs == 1
            || num_inputs == 2
            || indices == output_set =>
        {
            vec![(0..num_inputs).collect()]
        }
        Optimize::Greedy => greedy_path(&input_sets, &output_set, &sizes, limit),
        _ => optimal_path(&input_sets, &output_set, &sizes, limit),
    };
    let (mut cost_list, mut scale_list, mut size_list, mut contractions) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut term_list = input_text;
    let count = path.len();
    for (cnum, positions) in path.iter().enumerate() {
        let mut sorted = positions.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let (out_inds, new_sets, removed, contract) =
            find_contraction(&sorted, &input_sets, &output_set);
        input_sets = new_sets;
        cost_list.push(flops(&contract, !removed.is_empty(), sorted.len(), &sizes));
        scale_list.push(contract.len());
        size_list.push(size_of(&out_inds, &sizes));
        let taken: Vec<String> = sorted.iter().map(|&x| term_list.remove(x)).collect();
        let result = if cnum + 1 == count {
            output_text.clone()
        } else {
            let mut by_size: Vec<(usize, char)> =
                out_inds.iter().map(|&c| (sizes[&c], c)).collect();
            by_size.sort_unstable();
            by_size.into_iter().map(|(_, c)| c).collect()
        };
        term_list.push(result.clone());
        contractions.push(Contraction {
            positions: sorted,
            subscripts: format!("{}->{result}", taken.join(",")),
            remaining: format!("{}->{output_text}", term_list.join(",")),
            result,
        });
    }
    if term_list.len() != 1 {
        return Err(NumError::new(
            crate::error::ErrorKind::Runtime,
            format!(
                "Invalid einsum_path is specified: {} more operands has to be contracted.",
                term_list.len() - 1
            ),
        ));
    }
    let inner = parsed
        .inputs
        .iter()
        .map(|t| t.iter().copied().collect::<Set>().len())
        .sum::<usize>()
        > indices.len();
    let naive_cost = flops(&indices, inner, num_inputs, &sizes);
    Ok(Plan {
        path,
        contractions,
        cost_list,
        scale_list,
        size_list,
        naive_cost,
        num_indices: indices.len(),
        overall: format!(
            "{}->{output_text}",
            parsed
                .inputs
                .iter()
                .map(|t| t.iter().collect::<String>())
                .collect::<Vec<_>>()
                .join(",")
        ),
    })
}

/// A number the way Python writes `f"{x:.3e}"`: `1.200e+01`.
fn python_exp(x: f64) -> String {
    let text = format!("{x:.3e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let e: i32 = exponent.parse().unwrap_or(0);
    format!("{mantissa}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// `numpy.einsum_path(subscripts, *operands, optimize, memory_limit)`: the order of contractions and NumPy's report of it.
///
/// # Errors
/// `ValueError` for subscripts that do not fit the operands, or an explicit path that leaves operands uncontracted.
pub fn einsum_path_with<T>(
    subscripts: &str,
    operands: &[&NdArray<T>],
    optimize: Optimize,
    memory_limit: Option<usize>,
) -> Result<EinsumPath> {
    let ndims: Vec<usize> = operands.iter().map(|a| a.ndim()).collect();
    let parsed = parse(subscripts, &ndims)?;
    let shapes: Vec<&[usize]> = operands.iter().map(|a| a.shape()).collect();
    let plan = plan_path(&parsed, &shapes, optimize, memory_limit)?;
    let opt_cost = plan.cost_list.iter().sum::<usize>() + 1;
    let speedup = plan.naive_cost as f64 / opt_cost as f64;
    let largest = plan.size_list.iter().copied().max().unwrap_or(1);
    let mut report = format!("  Complete contraction:  {}\n", plan.overall);
    report += &format!("         Naive scaling:  {}\n", plan.num_indices);
    report += &format!(
        "     Optimized scaling:  {}\n",
        plan.scale_list.iter().copied().max().unwrap_or(0)
    );
    report += &format!(
        "      Naive FLOP count:  {}\n",
        python_exp(plan.naive_cost as f64)
    );
    report += &format!("  Optimized FLOP count:  {}\n", python_exp(opt_cost as f64));
    report += &format!("   Theoretical speedup:  {speedup:3.3}\n");
    report += &format!(
        "  Largest intermediate:  {} elements\n",
        python_exp(largest as f64)
    );
    report += &"-".repeat(74);
    report += "\n";
    report += &format!("{:>6} {:>24} {:>40}\n", "scaling", "current", "remaining");
    report += &"-".repeat(74);
    for (n, c) in plan.contractions.iter().enumerate() {
        report += &format!(
            "\n{:4}    {:>24} {:>40}",
            plan.scale_list[n], c.subscripts, c.remaining
        );
    }
    Ok(EinsumPath {
        path: plan.path,
        contractions: plan.contractions,
        report,
    })
}

/// `numpy.einsum_path(subscripts, *operands)` with the greedy search: the path (positions contracted at each step) and the
/// report.
///
/// # Errors
/// `ValueError` for subscripts that do not fit the operands.
pub fn einsum_path<T>(
    subscripts: &str,
    operands: &[&NdArray<T>],
) -> Result<(Vec<Vec<usize>>, String)> {
    let p = einsum_path_with(subscripts, operands, Optimize::Greedy, None)?;
    Ok((p.path, p.report))
}
