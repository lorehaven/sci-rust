//! `scipy.ndimage` filters: `correlate`, `convolve`, the 1-D forms, `uniform_filter`, `gaussian_filter`, `sobel`, `prewitt`,
//! `laplace`, `minimum_filter`, `maximum_filter`, `median_filter`, `percentile_filter`, `rank_filter`.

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
    for o in 0..outer {
        if inner == 1 {
            let line = &data[o * n..(o + 1) * n];
            let dst = &mut out[o * n..(o + 1) * n];
            for i in (0..lo).chain(hi..n) {
                dst[i] = edge(o * n, i);
            }
            // four outputs per pass: their sums are independent, each added up in the order of the weights
            let mut i = lo;
            while i + 4 <= hi {
                let first = (i as isize - centre) as usize;
                let win = &line[first..first + size + 3];
                let mut s = [0.0_f64; 4];
                for (k, w) in weights.iter().enumerate() {
                    s[0] += w * win[k];
                    s[1] += w * win[k + 1];
                    s[2] += w * win[k + 2];
                    s[3] += w * win[k + 3];
                }
                dst[i..i + 4].copy_from_slice(&s);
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
    let pick = |a: f64, b: f64| if min { a.min(b) } else { a.max(b) };
    for d in 0..shape.len() {
        let (n, w) = (shape[d], size[d]);
        if w == 1 {
            continue;
        }
        let table = window_tables(&[n], &[1], &[w], &[0], mode).remove(0);
        let mut next = vec![0.0; data.len()];
        for base in (0..data.len()).filter(|&i| (i / st[d]).is_multiple_of(n)) {
            for i in 0..n {
                let mut acc: Option<f64> = None;
                for k in 0..w {
                    let t = table[i * w + k];
                    let v = if t == OUTSIDE {
                        cval
                    } else {
                        data[base + t * st[d]]
                    };
                    acc = Some(acc.map_or(v, |a| pick(a, v)));
                }
                next[base + i * st[d]] = acc.unwrap_or(cval);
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
    if (rank == 0 || rank == count as isize - 1)
        && !data.iter().any(|v| v.is_nan())
        && !cval.is_nan()
    {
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
            let (_, v, _) = window.select_nth_unstable(rank as usize);
            out[row * nl + x] = from_order_key(*v);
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
