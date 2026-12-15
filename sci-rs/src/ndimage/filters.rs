//! `scipy.ndimage` filters: `correlate`, `convolve`, the 1-D forms, `uniform_filter`, `gaussian_filter`, `sobel`, `prewitt`,
//! `laplace`, `minimum_filter`, `maximum_filter`, `median_filter`, `percentile_filter`, `rank_filter`.

use crate::widest::widened;
use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// How the input is extended beyond its edges.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum BoundaryMode {
    /// `d c b a | a b c d | d c b a` (the default).
    #[default]
    Reflect,
    /// A constant value (`cval`).
    Constant,
    /// A constant value (`cval`), interpolated with the samples inside as well (`grid-constant`; as `Constant` for filters).
    GridConstant,
    /// The edge value repeated.
    Nearest,
    /// `d c b | a b c d | c b a`.
    Mirror,
    /// `a b c d | a b c d | a b c d`.
    Wrap,
    /// Like `Wrap` (`grid-wrap`).
    GridWrap,
}

/// The input index for the (possibly out-of-range) index `i` of an axis of length `n`; `None` for the constant mode.
pub(super) fn extend_index(i: isize, n: usize, mode: BoundaryMode) -> Option<usize> {
    let n = n as isize;
    if (0..n).contains(&i) {
        return Some(i as usize);
    }
    match mode {
        BoundaryMode::Constant | BoundaryMode::GridConstant => None,
        BoundaryMode::Nearest => Some(i.clamp(0, n - 1) as usize),
        BoundaryMode::Wrap | BoundaryMode::GridWrap => Some(i.rem_euclid(n) as usize),
        BoundaryMode::Reflect => {
            let period = 2 * n;
            let mut j = i.rem_euclid(period);
            if j >= n {
                j = period - 1 - j;
            }
            Some(j as usize)
        }
        BoundaryMode::Mirror => {
            if n == 1 {
                return Some(0);
            }
            let period = 2 * (n - 1);
            let mut j = i.rem_euclid(period);
            if j >= n {
                j = period - j;
            }
            Some(j as usize)
        }
    }
}

pub(super) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Marks a window position outside the input in a [`window_tables`] entry (the constant modes).
const OUTSIDE: usize = usize::MAX;

/// For every axis, the offset in the flat input of the position that kernel index `k` reaches from output index `i`
/// (`table[d][i * wshape[d] + k]`), or [`OUTSIDE`]: the extension of the edges worked out once per axis, not once per pixel and
/// kernel element.
fn window_tables(
    shape: &[usize],
    st: &[usize],
    wshape: &[usize],
    origins: &[isize],
    mode: BoundaryMode,
) -> Vec<Vec<usize>> {
    (0..shape.len())
        .map(|d| {
            let mut t = Vec::with_capacity(shape[d] * wshape[d]);
            for i in 0..shape[d] {
                for k in 0..wshape[d] {
                    let pos = i as isize + k as isize - (wshape[d] / 2) as isize - origins[d];
                    t.push(extend_index(pos, shape[d], mode).map_or(OUTSIDE, |jj| jj * st[d]));
                }
            }
            t
        })
        .collect()
}

/// Calls `f(output flat index, input flat index or None)` for every output position and, in the order of the kernel's flat
/// index, every kernel element (`None` for an element outside the input).
fn for_each_window(
    shape: &[usize],
    wshape: &[usize],
    tables: &[Vec<usize>],
    mut f: impl FnMut(usize, usize, Option<usize>),
) {
    let (nd, count): (usize, usize) = (shape.len(), wshape.iter().product());
    let wst = strides(wshape);
    // the kernel coordinates of every kernel element
    let mut kc = Vec::with_capacity(count * nd);
    for wk in 0..count {
        for d in 0..nd {
            kc.push((wk / wst[d]) % wshape[d]);
        }
    }
    let total: usize = shape.iter().product();
    let mut idx = vec![0_usize; nd];
    for flat in 0..total {
        for wk in 0..count {
            let mut at = 0_usize;
            let mut inside = true;
            for d in 0..nd {
                let t = tables[d][idx[d] * wshape[d] + kc[wk * nd + d]];
                if t == OUTSIDE {
                    inside = false;
                    break;
                }
                at += t;
            }
            f(flat, wk, inside.then_some(at));
        }
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

fn axis_index(axis: isize, ndim: usize) -> Result<usize> {
    let a = if axis < 0 { axis + ndim as isize } else { axis };
    if a < 0 || a >= ndim as isize {
        return Err(NumError::new(
            ErrorKind::Axis,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        ));
    }
    Ok(a as usize)
}

/// The `L` outputs of [`correlate1d`] whose windows start at the first `L` places of `win`.
#[inline(always)]
fn correlate_block<const L: usize>(win: &[f64], weights: &[f64], out: &mut [f64]) {
    let mut s = [0.0_f64; L];
    for (k, w) in weights.iter().enumerate() {
        let at: &[f64; L] = win[k..]
            .first_chunk()
            .expect("the windows lie inside the line");
        for (s, v) in s.iter_mut().zip(at) {
            *s += w * v;
        }
    }
    out.copy_from_slice(&s);
}

/// The lines of [`correlate1d`]: the positions `lo..hi` of every line have their window inside it, the others are `edge`'s.
/// Not compiled for AVX-512: measured slower on short lines and no faster on long ones.
fn correlate_lines(
    data: &[f64],
    out: &mut [f64],
    weights: &[f64],
    shape: [usize; 3],
    span: [usize; 2],
    centre: isize,
    edge: impl Fn(usize, usize) -> f64,
) {
    let ([outer, inner, n], [lo, hi]) = (shape, span);
    let size = weights.len();
    for o in 0..outer {
        if inner == 1 {
            let line = &data[o * n..(o + 1) * n];
            let dst = &mut out[o * n..(o + 1) * n];
            for i in (0..lo).chain(hi..n) {
                dst[i] = edge(o * n, i);
            }
            // several outputs per pass: their sums are independent, each added up in the order of the weights
            let mut i = lo;
            while i + 32 <= hi {
                let first = (i as isize - centre) as usize;
                correlate_block::<32>(
                    &line[first..first + size + 31],
                    weights,
                    &mut dst[i..i + 32],
                );
                i += 32;
            }
            while i + 4 <= hi {
                let first = (i as isize - centre) as usize;
                correlate_block::<4>(&line[first..first + size + 3], weights, &mut dst[i..i + 4]);
                i += 4;
            }
            while i < hi {
                let first = (i as isize - centre) as usize;
                let mut acc = 0.0;
                for (k, w) in weights.iter().enumerate() {
                    acc += w * line[first + k];
                }
                dst[i] = acc;
                i += 1;
            }
        } else {
            for i in 0..n {
                let row = o * n * inner + i * inner;
                if i < lo || i >= hi {
                    for inn in 0..inner {
                        out[row + inn] = edge(o * n * inner + inn, i);
                    }
                    continue;
                }
                // whole rows of the other positions at once, one weight after another
                let first = (i as isize - centre) as usize;
                let dst = &mut out[row..row + inner];
                for (k, w) in weights.iter().enumerate() {
                    let src = &data[o * n * inner + (first + k) * inner..][..inner];
                    for (a, v) in dst.iter_mut().zip(src) {
                        *a += w * v;
                    }
                }
            }
        }
    }
}

/// `scipy.ndimage.correlate1d(input, weights, axis, mode, cval, origin)`.
///
/// # Errors
/// `ValueError` for empty weights; `AxisError`.
pub fn correlate1d(
    input: &NdArray<f64>,
    weights: &[f64],
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
    origin: isize,
) -> Result<NdArray<f64>> {
    if weights.is_empty() {
        return Err(value_error("no filter weights given"));
    }
    let shape = input.shape().to_vec();
    let ax = axis_index(axis, shape.len())?;
    let data = input.to_vec();
    let n = shape[ax];
    let inner: usize = shape[ax + 1..].iter().product();
    let outer: usize = shape[..ax].iter().product();
    let size = weights.len();
    let centre = (size / 2) as isize + origin;
    let mut out = vec![0.0; data.len()];
    // the value at position `i` along the axis in the line that starts at `base`, the window reaching over the edge
    let edge = |base: usize, i: usize| -> f64 {
        let first = i as isize - centre;
        let mut acc = 0.0;
        for (k, w) in weights.iter().enumerate() {
            let v = match extend_index(first + k as isize, n, mode) {
                Some(jj) => data[base + jj * inner],
                None => cval,
            };
            acc += w * v;
        }
        acc
    };
    // the positions whose window lies inside the line
    let lo = (centre.max(0) as usize).min(n);
    let hi = (n as isize + centre - size as isize + 1).clamp(lo as isize, n as isize) as usize;
    correlate_lines(
        &data,
        &mut out,
        weights,
        [outer, inner, n],
        [lo, hi],
        centre,
        edge,
    );
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.convolve1d(input, weights, axis, mode, cval, origin)`.
///
/// # Errors
/// As [`correlate1d`].
pub fn convolve1d(
    input: &NdArray<f64>,
    weights: &[f64],
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
    origin: isize,
) -> Result<NdArray<f64>> {
    let rev: Vec<f64> = weights.iter().rev().copied().collect();
    let origin = if weights.len().is_multiple_of(2) {
        origin + 1
    } else {
        origin
    };
    correlate1d(input, &rev, axis, mode, cval, -origin)
}

/// `scipy.ndimage.correlate(input, weights, mode, cval)`: the n-dimensional correlation with `weights` (same number of axes).
///
/// # Errors
/// `ValueError` if the weights have another number of dimensions.
pub fn correlate(
    input: &NdArray<f64>,
    weights: &NdArray<f64>,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    correlate_origin(input, weights, mode, cval, &vec![0; input.ndim()])
}

/// `scipy.ndimage.correlate(input, weights, mode, cval, origin)` with an origin per axis.
///
/// # Errors
/// `ValueError` if the weights or origins have another number of dimensions.
pub fn correlate_origin(
    input: &NdArray<f64>,
    weights: &NdArray<f64>,
    mode: BoundaryMode,
    cval: f64,
    origins: &[isize],
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let wshape = weights.shape().to_vec();
    if wshape.len() != shape.len() || origins.len() != shape.len() {
        return Err(value_error("filter weights array has incorrect shape."));
    }
    let data = input.to_vec();
    let w = weights.to_vec();
    let st = strides(&shape);
    let tables = window_tables(&shape, &st, &wshape, origins, mode);
    let mut out = vec![0.0; data.len()];
    let nd = shape.len();
    if nd == 0 || data.is_empty() || wshape.contains(&0) {
        for_each_window(&shape, &wshape, &tables, |flat, wk, at| {
            out[flat] += w[wk] * at.map_or(cval, |a| data[a]);
        });
        return NdArray::from_vec(out, &shape);
    }
    // one kernel element at a time over a whole row of outputs: the terms of an output are added in the order of the kernel's flat
    // index, as in `for_each_window`, and inside the row the input is a shifted slice, which the compiler turns into vector code
    let last = nd - 1;
    let (nl, wl) = (shape[last], wshape[last]);
    let centre = (wl / 2) as isize + origins[last];
    let wst = strides(&wshape);
    let count: usize = wshape.iter().product();
    let mut idx = vec![0_usize; last];
    for row in 0..data.len() / nl {
        let dst = &mut out[row * nl..(row + 1) * nl];
        for (wk, &wv) in w.iter().enumerate().take(count) {
            let mut at = 0_usize;
            let mut inside = true;
            for d in 0..last {
                let t = tables[d][idx[d] * wshape[d] + (wk / wst[d]) % wshape[d]];
                if t == OUTSIDE {
                    inside = false;
                    break;
                }
                at += t;
            }
            if !inside {
                for o in dst.iter_mut() {
                    *o += wv * cval;
                }
                continue;
            }
            let kl = wk % wl;
            let shift = kl as isize - centre;
            let lo = ((-shift).max(0) as usize).min(nl);
            let hi = (nl as isize - shift).clamp(lo as isize, nl as isize) as usize;
            for x in (0..lo).chain(hi..nl) {
                let t = tables[last][x * wl + kl];
                dst[x] += wv * if t == OUTSIDE { cval } else { data[at + t] };
            }
            if hi > lo {
                let src = &data[(at as isize + lo as isize + shift) as usize..][..hi - lo];
                for (o, v) in dst[lo..hi].iter_mut().zip(src) {
                    *o += wv * v;
                }
            }
        }
        for d in (0..last).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.convolve(input, weights, mode, cval)`.
///
/// # Errors
/// As [`correlate`].
pub fn convolve(
    input: &NdArray<f64>,
    weights: &NdArray<f64>,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let w = weights.to_vec();
    let rev: Vec<f64> = w.iter().rev().copied().collect();
    let flipped = NdArray::from_vec(rev, weights.shape())?;
    let origins: Vec<isize> = weights
        .shape()
        .iter()
        .map(|s| if s.is_multiple_of(2) { -1 } else { 0 })
        .collect();
    correlate_origin(input, &flipped, mode, cval, &origins)
}

/// The Gaussian kernel (`order` the derivative) of `gaussian_filter1d`.
fn gaussian_kernel1d(sigma: f64, order: usize, radius: usize) -> Vec<f64> {
    let sigma2 = sigma * sigma;
    let x: Vec<f64> = (0..=2 * radius).map(|i| i as f64 - radius as f64).collect();
    let mut phi: Vec<f64> = x.iter().map(|v| (-0.5 / sigma2 * v * v).exp()).collect();
    let total: f64 = phi.iter().sum();
    phi.iter_mut().for_each(|v| *v /= total);
    if order == 0 {
        return phi;
    }
    let mut q = vec![0.0; order + 1];
    q[0] = 1.0;
    for _ in 0..order {
        let mut next = vec![0.0; order + 1];
        // D q + P q: derivative of the polynomial plus q * p'(x), p'(x) = -x / sigma2
        for k in 1..=order {
            next[k - 1] += k as f64 * q[k];
        }
        for k in 0..order {
            next[k + 1] += q[k] / -sigma2;
        }
        q = next;
    }
    x.iter()
        .zip(&phi)
        .map(|(xv, p)| (0..=order).map(|k| xv.powi(k as i32) * q[k]).sum::<f64>() * p)
        .collect()
}

/// `scipy.ndimage.gaussian_filter1d(input, sigma, axis, order, mode, cval, truncate)`.
///
/// # Errors
/// `ValueError` for a non-positive sigma; `AxisError`.
pub fn gaussian_filter1d(
    input: &NdArray<f64>,
    sigma: f64,
    axis: isize,
    order: usize,
    mode: BoundaryMode,
    cval: f64,
    truncate: f64,
) -> Result<NdArray<f64>> {
    if sigma <= 0.0 {
        return Err(value_error("sigma must be positive"));
    }
    let radius = (truncate * sigma + 0.5) as usize;
    let weights: Vec<f64> = gaussian_kernel1d(sigma, order, radius)
        .into_iter()
        .rev()
        .collect();
    correlate1d(input, &weights, axis, mode, cval, 0)
}

/// `scipy.ndimage.gaussian_filter(input, sigma, order, mode, cval, truncate)` with one `sigma` for every axis.
///
/// # Errors
/// As [`gaussian_filter1d`].
pub fn gaussian_filter(
    input: &NdArray<f64>,
    sigma: f64,
    order: usize,
    mode: BoundaryMode,
    cval: f64,
    truncate: f64,
) -> Result<NdArray<f64>> {
    let mut out = input.copy();
    for axis in 0..input.ndim() {
        out = gaussian_filter1d(&out, sigma, axis as isize, order, mode, cval, truncate)?;
    }
    Ok(out)
}

/// `scipy.ndimage.uniform_filter1d(input, size, axis, mode, cval, origin)`.
///
/// # Errors
/// `ValueError` for a size below one; `AxisError`.
pub fn uniform_filter1d(
    input: &NdArray<f64>,
    size: usize,
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
    origin: isize,
) -> Result<NdArray<f64>> {
    if size < 1 {
        return Err(value_error("incorrect filter size"));
    }
    correlate1d(
        input,
        &vec![1.0 / size as f64; size],
        axis,
        mode,
        cval,
        origin,
    )
}

/// `scipy.ndimage.uniform_filter(input, size, mode, cval)`.
///
/// # Errors
/// As [`uniform_filter1d`].
pub fn uniform_filter(
    input: &NdArray<f64>,
    size: usize,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let mut out = input.copy();
    for axis in 0..input.ndim() {
        out = uniform_filter1d(&out, size, axis as isize, mode, cval, 0)?;
    }
    Ok(out)
}

fn derivative_filter(
    input: &NdArray<f64>,
    axis: isize,
    deriv: [f64; 3],
    smooth: [f64; 3],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let nd = input.ndim();
    let ax = axis_index(axis, nd)?;
    let mut out = correlate1d(input, &deriv, ax as isize, mode, cval, 0)?;
    for d in 0..nd {
        if d != ax {
            out = correlate1d(&out, &smooth, d as isize, mode, cval, 0)?;
        }
    }
    Ok(out)
}

/// `scipy.ndimage.sobel(input, axis, mode, cval)`.
///
/// # Errors
/// `AxisError`.
pub fn sobel(
    input: &NdArray<f64>,
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    derivative_filter(input, axis, [-1.0, 0.0, 1.0], [1.0, 2.0, 1.0], mode, cval)
}

/// `scipy.ndimage.prewitt(input, axis, mode, cval)`.
///
/// # Errors
/// `AxisError`.
pub fn prewitt(
    input: &NdArray<f64>,
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    derivative_filter(input, axis, [-1.0, 0.0, 1.0], [1.0, 1.0, 1.0], mode, cval)
}

/// `scipy.ndimage.laplace(input, mode, cval)`.
///
/// # Errors
/// None for valid input.
pub fn laplace(input: &NdArray<f64>, mode: BoundaryMode, cval: f64) -> Result<NdArray<f64>> {
    let mut total = vec![0.0; input.size()];
    for axis in 0..input.ndim() {
        let part = correlate1d(input, &[1.0, -2.0, 1.0], axis as isize, mode, cval, 0)?.to_vec();
        for (t, p) in total.iter_mut().zip(part) {
            *t += p;
        }
    }
    NdArray::from_vec(total, input.shape())
}

widened! {
    /// `out[i] = min(out[i], v[i])` (or the maximum), for values without NaN.
    #[inline(never)]
    fn fold_slice(out: &mut [f64], v: &[f64], min: bool) {
        let v = &v[..out.len()];
        if min {
            for (o, &x) in out.iter_mut().zip(v) {
                *o = if x < *o { x } else { *o };
            }
        } else {
            for (o, &x) in out.iter_mut().zip(v) {
                *o = if x > *o { x } else { *o };
            }
        }
    }
}

widened! {
    /// `out[i] = min(out[i], c)` (or the maximum), for values without NaN.
    #[inline(never)]
    fn fold_constant(out: &mut [f64], c: f64, min: bool) {
        if min {
            for o in out {
                *o = if c < *o { c } else { *o };
            }
        } else {
            for o in out {
                *o = if c > *o { c } else { *o };
            }
        }
    }
}

/// The minimum (`min`) or maximum over a rectangular window, as 1-D passes along each axis: the window of the pass is the
/// window of that axis, and positions outside the input are `cval` (constant modes) or the extended input.
fn extreme_filter(
    shape: &[usize],
    st: &[usize],
    mut data: Vec<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
    min: bool,
) -> Result<NdArray<f64>> {
    for d in 0..shape.len() {
        let (n, w) = (shape[d], size[d]);
        if w == 1 || data.is_empty() {
            continue;
        }
        let table = window_tables(&[n], &[1], &[w], &[0], mode).remove(0);
        let inner = st[d];
        let mut next = vec![0.0; data.len()];
        // blocks of `n` slices of `inner` contiguous values: the window along the axis moves slice by slice, and each slice is
        // folded into the output slice as a whole (a vectorisable pass over `inner` values)
        for (src, dst) in data
            .chunks_exact(n * inner)
            .zip(next.chunks_exact_mut(n * inner))
        {
            // along the last axis the slices are single values: the interior positions, whose windows lie inside the lane, are folded
            // tap by tap over the whole lane instead
            let c = w / 2;
            let interior = if inner == 1 && n >= w {
                let (lo, hi) = (c, n - (w - 1 - c));
                (table[lo * w] == 0 && table[(hi - 1) * w + w - 1] == n - 1).then_some(lo..hi)
            } else {
                None
            };
            if let Some(range) = &interior {
                let (lo, hi) = (range.start, range.end);
                dst[lo..hi].copy_from_slice(&src[0..hi - lo]);
                for k in 1..w {
                    fold_slice(&mut dst[lo..hi], &src[k..k + hi - lo], min);
                }
            }
            for i in 0..n {
                if interior.as_ref().is_some_and(|r| r.contains(&i)) {
                    continue;
                }
                let out = &mut dst[i * inner..(i + 1) * inner];
                let taps = &table[i * w..(i + 1) * w];
                let first = taps[0];
                if first == OUTSIDE {
                    out.fill(cval);
                } else {
                    out.copy_from_slice(&src[first * inner..(first + 1) * inner]);
                }
                for &t in &taps[1..] {
                    if t == OUTSIDE {
                        fold_constant(out, cval, min);
                    } else {
                        fold_slice(out, &src[t * inner..(t + 1) * inner], min);
                    }
                }
            }
        }
        data = next;
    }
    NdArray::from_vec(data, shape)
}

/// The bits of `v` as an integer that orders like `f64::total_cmp`.
#[inline]
fn order_key(v: f64) -> u64 {
    let b = v.to_bits();
    if b >> 63 == 1 { !b } else { b | 1 << 63 }
}

/// The value of an [`order_key`].
#[inline]
fn from_order_key(k: u64) -> f64 {
    f64::from_bits(if k >> 63 == 1 { k & !(1 << 63) } else { !k })
}

/// The `rank`-th smallest of `window` (a total order on the keys): one counting pass around `pivot`, a guess of the answer, then a
/// selection only among the values on the side of the pivot where the answer lies. Reorders `window`.
#[inline(never)]
fn select_near(window: &mut [u64], rank: usize, pivot: u64) -> u64 {
    const SMALL: usize = 64;
    let n = window.len();
    if n > SMALL {
        return *window.select_nth_unstable(rank).1;
    }
    let (mut less, mut le) = (0_usize, 0_usize);
    for &v in window.iter() {
        less += usize::from(v < pivot);
        le += usize::from(v <= pivot);
    }
    if rank >= less && rank < le {
        return pivot;
    }
    let mut buf = [0_u64; SMALL];
    let mut m = 0;
    if rank < less {
        for &v in window.iter() {
            buf[m] = v;
            m += usize::from(v < pivot);
        }
        *buf[..m].select_nth_unstable(rank).1
    } else {
        for &v in window.iter() {
            buf[m] = v;
            m += usize::from(v > pivot);
        }
        *buf[..m].select_nth_unstable(rank - le).1
    }
}

/// A rank filter over a rectangular window: the `rank`-th smallest value (negative ranks count from the largest).
///
/// # Errors
/// `ValueError` for a rank outside the window or an empty size.
pub fn rank_filter(
    input: &NdArray<f64>,
    rank: isize,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    if size.len() != shape.len() || size.contains(&0) {
        return Err(value_error("sizes must have one positive entry per axis"));
    }
    let count: usize = size.iter().product();
    let rank = if rank < 0 {
        rank + count as isize
    } else {
        rank
    };
    if rank < 0 || rank >= count as isize {
        return Err(value_error("rank not within filter footprint size"));
    }
    let data = input.to_vec();
    let st = strides(&shape);
    let origins = vec![0_isize; shape.len()];
    // `f64::min`/`max` do not order -0.0 below +0.0 as the total order of the other ranks does, so a -0.0 anywhere
    // (data or constant) keeps the extremes on the selection path, as NaN does
    let plain = |v: f64| !(v.is_nan() || (v == 0.0 && v.is_sign_negative()));
    if (rank == 0 || rank == count as isize - 1) && data.iter().all(|&v| plain(v)) && plain(cval) {
        // the extreme of a rectangle is the extreme of the extremes along each axis in turn
        return extreme_filter(&shape, &st, data, size, mode, cval, rank == 0);
    }
    if shape.is_empty() {
        // a single value: its own window
        return NdArray::from_vec(data, &shape);
    }
    let tables = window_tables(&shape, &st, size, &origins, mode);
    let mut out = vec![0.0; data.len()];
    // the values as integers of the same order (the total order of `f64`), so the selection compares integers
    let data: Vec<u64> = data.iter().map(|&v| order_key(v)).collect();
    let cval = order_key(cval);
    let nd = shape.len();
    let last = nd - 1;
    let (nl, wl) = (shape[last], size[last]);
    let centre = wl / 2;
    let wst = strides(size);
    // the windows of a whole row of outputs at once, one kernel element after another: `windows[x * count + wk]`
    let mut windows = vec![0_u64; nl * count];
    let mut idx = vec![0_usize; last];
    // the previous output, a pivot close to the next one (neighbouring windows share most of their values)
    let mut pivot = u64::MAX / 2;
    for row in 0..data.len() / nl.max(1) {
        for wk in 0..count {
            let mut at = 0_usize;
            let mut inside = true;
            for d in 0..last {
                let t = tables[d][idx[d] * size[d] + (wk / wst[d]) % size[d]];
                if t == OUTSIDE {
                    inside = false;
                    break;
                }
                at += t;
            }
            if !inside {
                for x in 0..nl {
                    windows[x * count + wk] = cval;
                }
                continue;
            }
            let kl = wk % wl;
            let shift = kl as isize - centre as isize;
            let lo = ((-shift).max(0) as usize).min(nl);
            let hi = (nl as isize - shift).clamp(lo as isize, nl as isize) as usize;
            for x in (0..lo).chain(hi..nl) {
                let t = tables[last][x * wl + kl];
                windows[x * count + wk] = if t == OUTSIDE { cval } else { data[at + t] };
            }
            if hi > lo {
                let src = &data[(at as isize + lo as isize + shift) as usize..][..hi - lo];
                for (x, v) in (lo..hi).zip(src) {
                    windows[x * count + wk] = *v;
                }
            }
        }
        for (x, window) in windows.chunks_exact_mut(count).enumerate() {
            let key = select_near(window, rank as usize, pivot);
            pivot = key;
            out[row * nl + x] = from_order_key(key);
        }
        for d in (0..last).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.minimum_filter(input, size, mode, cval)`.
///
/// # Errors
/// As [`rank_filter`].
pub fn minimum_filter(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    rank_filter(input, 0, size, mode, cval)
}

/// `scipy.ndimage.maximum_filter(input, size, mode, cval)`.
///
/// # Errors
/// As [`rank_filter`].
pub fn maximum_filter(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    rank_filter(input, -1, size, mode, cval)
}

/// `scipy.ndimage.median_filter(input, size, mode, cval)`.
///
/// # Errors
/// As [`rank_filter`].
pub fn median_filter(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let count: usize = size.iter().product();
    rank_filter(input, (count / 2) as isize, size, mode, cval)
}

/// `scipy.ndimage.percentile_filter(input, percentile, size, mode, cval)`.
///
/// # Errors
/// As [`rank_filter`].
pub fn percentile_filter(
    input: &NdArray<f64>,
    percentile: f64,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let count: usize = size.iter().product();
    let p = if percentile < 0.0 {
        percentile + 100.0
    } else {
        percentile
    };
    let rank = if p < 100.0 {
        (count as f64 * p / 100.0) as isize
    } else {
        count as isize - 1
    };
    rank_filter(input, rank, size, mode, cval)
}

#[cfg(test)]
mod rank_tests {
    use super::*;

    fn rnd(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn select_near_matches_sorting() {
        let mut s = 5;
        for n in [1, 2, 3, 9, 25, 64, 65, 100] {
            for _ in 0..200 {
                // few distinct values give many ties
                let modulus = 1 + rnd(&mut s) % 12;
                let w: Vec<u64> = (0..n).map(|_| rnd(&mut s) % modulus).collect();
                let mut sorted = w.clone();
                sorted.sort_unstable();
                for (rank, &want) in sorted.iter().enumerate() {
                    let pivot = rnd(&mut s) % (modulus + 2);
                    let mut c = w.clone();
                    assert_eq!(select_near(&mut c, rank, pivot), want);
                }
            }
        }
    }

    #[test]
    fn rank_filter_matches_brute_force() {
        let mut s = 9;
        for (h, w) in [(1, 1), (1, 7), (6, 1), (9, 11)] {
            let mut data: Vec<f64> = (0..h * w).map(|_| (rnd(&mut s) % 6) as f64 - 2.0).collect();
            if h * w > 4 {
                data[3] = f64::NAN;
            }
            let img = NdArray::from_vec(data.clone(), &[h, w]).unwrap();
            for size in [[1, 1], [3, 3], [3, 5], [5, 2]] {
                let count = size[0] * size[1];
                for rank in 0..count as isize {
                    let got = rank_filter(&img, rank, &size, BoundaryMode::Constant, 0.5)
                        .unwrap()
                        .to_vec();
                    for i in 0..h {
                        for j in 0..w {
                            let mut win = Vec::new();
                            for a in 0..size[0] {
                                for b in 0..size[1] {
                                    let (y, x) = (
                                        i as isize + a as isize - (size[0] / 2) as isize,
                                        j as isize + b as isize - (size[1] / 2) as isize,
                                    );
                                    win.push(
                                        if y < 0 || x < 0 || y >= h as isize || x >= w as isize {
                                            0.5
                                        } else {
                                            data[y as usize * w + x as usize]
                                        },
                                    );
                                }
                            }
                            win.sort_by(f64::total_cmp);
                            let want = win[rank as usize];
                            let g = got[i * w + j];
                            assert!(
                                g == want || (g.is_nan() && want.is_nan()),
                                "{h}x{w} {size:?} r{rank}: {g} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Position `j` of an axis of length `n` under a boundary mode, or `None` for the constant.
    fn map_index(j: isize, n: usize, mode: BoundaryMode) -> Option<usize> {
        let n = n as isize;
        if (0..n).contains(&j) {
            return Some(j as usize);
        }
        match mode {
            BoundaryMode::Constant => None,
            BoundaryMode::Nearest => Some(j.clamp(0, n - 1) as usize),
            _ => {
                let m = j.rem_euclid(2 * n);
                Some(if m < n { m } else { 2 * n - 1 - m } as usize)
            }
        }
    }

    #[test]
    fn minimum_and_maximum_filters_match_brute_force() {
        let mut s = 21;
        for shape in [[1_usize, 1], [1, 9], [8, 1], [3, 4], [7, 13], [16, 5]] {
            let data: Vec<f64> = (0..shape[0] * shape[1])
                .map(|_| (rnd(&mut s) % 9) as f64 - 4.0)
                .collect();
            let img = NdArray::from_vec(data.clone(), &shape).unwrap();
            for size in [[1_usize, 1], [3, 1], [1, 5], [3, 3], [5, 7], [4, 2]] {
                for mode in [
                    BoundaryMode::Constant,
                    BoundaryMode::Nearest,
                    BoundaryMode::Reflect,
                ] {
                    for max in [false, true] {
                        let got = if max {
                            maximum_filter(&img, &size, mode, 1.5)
                        } else {
                            minimum_filter(&img, &size, mode, 1.5)
                        }
                        .unwrap()
                        .to_vec();
                        for i in 0..shape[0] {
                            for j in 0..shape[1] {
                                let mut best: Option<f64> = None;
                                for a in 0..size[0] {
                                    for b in 0..size[1] {
                                        let y = map_index(
                                            i as isize + a as isize - (size[0] / 2) as isize,
                                            shape[0],
                                            mode,
                                        );
                                        let x = map_index(
                                            j as isize + b as isize - (size[1] / 2) as isize,
                                            shape[1],
                                            mode,
                                        );
                                        let v = match (y, x) {
                                            (Some(y), Some(x)) => data[y * shape[1] + x],
                                            _ => 1.5,
                                        };
                                        best =
                                            Some(best.map_or(v, |p| {
                                                if max { p.max(v) } else { p.min(v) }
                                            }));
                                    }
                                }
                                assert_eq!(
                                    got[i * shape[1] + j],
                                    best.unwrap(),
                                    "{shape:?} {size:?} {mode:?} max={max} at {i},{j}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
