//! `scipy.ndimage` interpolation: `spline_filter`, `map_coordinates`, `affine_transform`, `shift`, `zoom`, `rotate`.
//!
//! A port of the way SciPy does it: the input is prefiltered into B-spline coefficients (the recursive filters of Unser, with
//! SciPy's boundary initialisations), then each output point is the sum of the coefficients under the spline at its input
//! coordinate. The coordinates beyond the edges are mapped by the same rules as SciPy's `map_coordinate`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop
)]

use crate::widest::widened;
use num_rs::ndarray::NdArray;

use super::filters::{BoundaryMode, strides};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The options shared by the interpolating functions.
#[derive(Clone, Copy, Debug)]
pub struct InterpOptions {
    /// The order of the spline, 0 to 5 (3 by default).
    pub order: usize,
    /// How the input is extended (`constant` by default).
    pub mode: BoundaryMode,
    /// The value beyond the edges for the constant modes.
    pub cval: f64,
    /// Whether to prefilter the input into spline coefficients (needed for an order above 1).
    pub prefilter: bool,
}

impl Default for InterpOptions {
    fn default() -> Self {
        Self {
            order: 3,
            mode: BoundaryMode::Constant,
            cval: 0.0,
            prefilter: true,
        }
    }
}

fn poles(order: usize) -> Vec<f64> {
    match order {
        2 => vec![8f64.sqrt() - 3.0],
        3 => vec![3f64.sqrt() - 2.0],
        4 => vec![
            (664.0 - 438_976f64.sqrt()).sqrt() + 304f64.sqrt() - 19.0,
            (664.0 + 438_976f64.sqrt()).sqrt() - 304f64.sqrt() - 19.0,
        ],
        5 => vec![
            (67.5 - 4436.25f64.sqrt()).sqrt() + 26.25f64.sqrt() - 6.5,
            (67.5 + 4436.25f64.sqrt()).sqrt() - 26.25f64.sqrt() - 6.5,
        ],
        _ => vec![],
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Init {
    Mirror,
    Reflect,
    Wrap,
}

fn filter_line(c: &mut [f64], poles: &[f64], init: Init) {
    let (lines, _) = c.as_chunks_mut::<1>();
    filter_lines(lines, poles, init);
}

/// The prefilter of `L` lines of one length side by side (`c[i][t]` is element `i` of line `t`): each line takes the operations
/// it would take alone, and the recursions, each a chain of dependent operations, run next to one another.
#[inline(always)]
fn filter_lines<const L: usize>(c: &mut [[f64; L]], poles: &[f64], init: Init) {
    let n = c.len();
    if n < 2 {
        return;
    }
    let mut gain = 1.0;
    for &z in poles {
        gain *= (1.0 - z) * (1.0 - 1.0 / z);
    }
    for v in c.as_flattened_mut() {
        *v *= gain;
    }
    // `acc[t] += w * c[i][t]`
    #[inline(always)]
    fn add<const L: usize>(acc: &mut [f64; L], w: f64, row: [f64; L]) {
        for (a, v) in acc.iter_mut().zip(row) {
            *a += w * v;
        }
    }
    for &z in poles {
        // the causal initialisation
        match init {
            Init::Mirror => {
                let z_n_1 = z.powi(n as i32 - 1);
                let mut z_i = z;
                let mut first = c[0];
                add(&mut first, z_n_1, c[n - 1]);
                for i in 1..n - 1 {
                    let (near, far) = (c[i], c[n - 1 - i]);
                    for t in 0..L {
                        first[t] += z_i * (near[t] + z_n_1 * far[t]);
                    }
                    z_i *= z;
                }
                c[0] = first.map(|v| v / (1.0 - z_n_1 * z_n_1));
            }
            Init::Reflect => {
                // the sum over the reflected, periodic extension: period 2n, symmetric about -1/2
                let z_n = z.powi(n as i32);
                let mut sum = c[0];
                let mut z_k = 1.0;
                for k in 1..=n {
                    z_k *= z;
                    add(&mut sum, z_k, c[k - 1]);
                }
                let mut z_k = z_n;
                for j in (1..n).rev() {
                    z_k *= z;
                    add(&mut sum, z_k, c[j]);
                }
                c[0] = sum.map(|v| v / (1.0 - z_n * z_n));
            }
            Init::Wrap => {
                let mut z_i = z;
                let mut first = c[0];
                for i in 1..n {
                    add(&mut first, z_i, c[n - i]);
                    z_i *= z;
                }
                c[0] = first.map(|v| v / (1.0 - z_i));
            }
        }
        let mut previous = c[0];
        for row in &mut c[1..] {
            add(row, z, previous);
            previous = *row;
        }
        // the anticausal initialisation
        match init {
            Init::Mirror => {
                let (before, last) = (c[n - 2], c[n - 1]);
                c[n - 1] = std::array::from_fn(|t| (z * before[t] + last[t]) * z / (z * z - 1.0));
            }
            Init::Reflect => c[n - 1] = c[n - 1].map(|v| v * (z / (z - 1.0))),
            Init::Wrap => {
                let mut z_i = z;
                let mut last = c[n - 1];
                for i in 0..n - 1 {
                    add(&mut last, z_i, c[i]);
                    z_i *= z;
                }
                c[n - 1] = last.map(|v| v * (z / (z_i - 1.0)));
            }
        }
        let mut next = c[n - 1];
        for row in c[..n - 1].iter_mut().rev() {
            *row = std::array::from_fn(|t| z * (next[t] - row[t]));
            next = *row;
        }
    }
}

fn init_of(mode: BoundaryMode) -> Init {
    match mode {
        BoundaryMode::GridWrap => Init::Wrap,
        BoundaryMode::Reflect | BoundaryMode::Nearest => Init::Reflect,
        BoundaryMode::Mirror
        | BoundaryMode::Constant
        | BoundaryMode::GridConstant
        | BoundaryMode::Wrap => Init::Mirror,
    }
}

widened! {
    /// [`filter_line`] on every line of `data` along an axis of length `n` and stride `step` (`total` elements in all), sixteen
    /// lines at a time.
    fn filter_along(data: &mut [f64], sizes: [usize; 3], ps: &[f64], init: Init) {
        let [n, step, total] = sizes;
        // the first element of every line along the axis
        let mut bases = (0..total)
            .step_by(n * step)
            .flat_map(|outer| outer..outer + step);
        let mut batch = vec![[0.0; 16]; n];
        let mut line = vec![0.0; n];
        loop {
            let mut group = [0; 16];
            let mut count = 0;
            for (slot, base) in group.iter_mut().zip(&mut bases) {
                *slot = base;
                count += 1;
            }
            if count == 16 {
                for (i, row) in batch.iter_mut().enumerate() {
                    *row = group.map(|base| data[base + i * step]);
                }
                filter_lines(&mut batch, ps, init);
                for (i, row) in batch.iter().enumerate() {
                    for (&base, &v) in group.iter().zip(row) {
                        data[base + i * step] = v;
                    }
                }
            } else {
                for &base in &group[..count] {
                    for (i, v) in line.iter_mut().enumerate() {
                        *v = data[base + i * step];
                    }
                    filter_line(&mut line, ps, init);
                    for (i, &v) in line.iter().enumerate() {
                        data[base + i * step] = v;
                    }
                }
                break;
            }
        }
    }
}

/// `scipy.ndimage.spline_filter1d(input, order, axis, mode)`.
///
/// # Errors
/// `ValueError` for an order outside 0 to 5; `AxisError`.
pub fn spline_filter1d(
    input: &NdArray<f64>,
    order: usize,
    axis: isize,
    mode: BoundaryMode,
) -> Result<NdArray<f64>> {
    if order > 5 {
        return Err(value_error("spline order not supported"));
    }
    let nd = input.ndim() as isize;
    let ax = if axis < 0 { axis + nd } else { axis };
    if ax < 0 || ax >= nd {
        return Err(NumError::new(
            ErrorKind::Axis,
            format!("axis {axis} is out of bounds for array of dimension {nd}"),
        ));
    }
    let ax = ax as usize;
    let mut data = input.to_vec();
    if order < 2 {
        return NdArray::from_vec(data, input.shape());
    }
    let (shape, st) = (input.shape().to_vec(), strides(input.shape()));
    let (n, step) = (shape[ax], st[ax]);
    let ps = poles(order);
    let init = init_of(mode);
    let total: usize = shape.iter().product();
    if total > 0 {
        filter_along(&mut data, [n, step, total], &ps, init);
    }
    NdArray::from_vec(data, input.shape())
}

/// `scipy.ndimage.spline_filter(input, order, mode)`: the filter along every axis.
///
/// # Errors
/// As [`spline_filter1d`].
pub fn spline_filter(
    input: &NdArray<f64>,
    order: usize,
    mode: BoundaryMode,
) -> Result<NdArray<f64>> {
    let mut out = input.copy();
    if order > 1 {
        for ax in 0..input.ndim() {
            out = spline_filter1d(&out, order, ax as isize, mode)?;
        }
    }
    Ok(out)
}

/// SciPy's `map_coordinate`: the coordinate `x` on an axis of length `len`, moved inside by the mode (`-1` for the constant).
fn map_coordinate(mut x: f64, len: usize, mode: BoundaryMode) -> f64 {
    let n = len as f64;
    let trunc = f64::trunc;
    if x < 0.0 {
        match mode {
            BoundaryMode::Mirror => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n - 2.0;
                    x += sz2 * trunc(-x / sz2);
                    x = if x <= 1.0 - n { x + sz2 } else { -x };
                }
            }
            BoundaryMode::Reflect => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n;
                    if x < -sz2 {
                        x += sz2 * trunc(-x / sz2);
                    }
                    x = if x < -n { x + sz2 } else { -x - 1.0 };
                }
            }
            BoundaryMode::Wrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz = n - 1.0;
                    x += sz * (trunc(-x / sz) + 1.0);
                }
            }
            BoundaryMode::GridWrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    x += n * (trunc(-x / n) + 1.0);
                }
            }
            BoundaryMode::Nearest => x = 0.0,
            BoundaryMode::Constant | BoundaryMode::GridConstant => x = -1.0,
        }
    } else if x > n - 1.0 {
        match mode {
            BoundaryMode::Mirror => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n - 2.0;
                    x -= sz2 * trunc(x / sz2);
                    if x >= n {
                        x = sz2 - x;
                    }
                }
            }
            BoundaryMode::Reflect => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n;
                    x -= sz2 * trunc(x / sz2);
                    if x >= n {
                        x = sz2 - x - 1.0;
                    }
                }
            }
            BoundaryMode::Wrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz = n - 1.0;
                    x -= sz * trunc(x / sz);
                }
            }
            BoundaryMode::GridWrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    x -= n * trunc(x / n);
                }
            }
            BoundaryMode::Nearest => x = n - 1.0,
            BoundaryMode::Constant | BoundaryMode::GridConstant => x = -1.0,
        }
    }
    x
}

/// The centred cardinal B-spline of degree `k` at `x`.
fn bspline(k: usize, x: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut binom = 1.0;
    let mut fact = 1.0;
    for i in 1..=k {
        fact *= i as f64;
    }
    for i in 0..=k + 1 {
        let t = x + (k as f64 + 1.0) / 2.0 - i as f64;
        if t > 0.0 {
            let term = binom * t.powi(k as i32);
            sum += if i % 2 == 0 { term } else { -term };
        }
        binom = binom * (k + 1 - i) as f64 / (i + 1) as f64;
    }
    sum / fact
}

/// No input position: the constant value is used.
const NONE: usize = usize::MAX;

/// The weight of the tap at distance `t` from the point, for a spline of degree `order` (the closed forms of the cardinal B-spline for
/// the degrees up to three, which are the ones used in practice).
fn spline_weight(order: usize, t: f64) -> f64 {
    let a = t.abs();
    match order {
        1 => {
            if a < 1.0 {
                1.0 - a
            } else {
                0.0
            }
        }
        2 => {
            if a < 0.5 {
                0.75 - a * a
            } else if a < 1.5 {
                let y = 1.5 - a;
                0.5 * y * y
            } else {
                0.0
            }
        }
        3 => {
            if a < 1.0 {
                2.0 / 3.0 - a * a + 0.5 * a * a * a
            } else if a < 2.0 {
                let y = 2.0 - a;
                y * y * y / 6.0
            } else {
                0.0
            }
        }
        _ => bspline(order, t),
    }
}

/// The stencil of one output point: for each axis `taps` indices with their weights, starting at `base[axis]` in `at` and `wt`.
struct Stencil<'a> {
    nd: usize,
    taps: usize,
    base: &'a [usize],
    at: &'a [usize],
    wt: &'a [f64],
    st: &'a [usize],
    data: &'a [f64],
    cval: f64,
}

impl Stencil<'_> {
    /// Adds the terms of axes `d..` to `sum`, given the product `w` of the weights and the offset `off` of the axes before.
    fn walk(&self, d: usize, w: f64, off: usize, sum: &mut f64) {
        if d == self.nd {
            *sum += w * if off == NONE {
                self.cval
            } else {
                self.data[off]
            };
            return;
        }
        let b = self.base[d];
        if d + 1 == self.nd {
            // the last axis: its terms directly, without a call for each
            for h in 0..self.taps {
                let a = self.at[b + h];
                let v = if off == NONE || a == NONE {
                    self.cval
                } else {
                    self.data[off + a * self.st[d]]
                };
                *sum += w * self.wt[b + h] * v;
            }
            return;
        }
        for h in 0..self.taps {
            let a = self.at[b + h];
            let next = if off == NONE || a == NONE {
                NONE
            } else {
                off + a * self.st[d]
            };
            self.walk(d + 1, w * self.wt[b + h], next, sum);
        }
    }
}

/// The stencil of one axis of length `len` at the coordinate `coord` (before the padding is added): the `at.len()` indices and weights,
/// or `false` if the point is outside and takes the constant.
fn axis_stencil(
    coord: f64,
    len: usize,
    npad: usize,
    o: &InterpOptions,
    at: &mut [usize],
    wt: &mut [f64],
) -> bool {
    let order = o.order;
    let mut c = coord + npad as f64;
    if o.mode != BoundaryMode::GridConstant {
        c = map_coordinate(c, len, o.mode);
    }
    if !(c > -1.0 || o.mode == BoundaryMode::GridConstant) || c.is_nan() {
        return false;
    }
    let start = if order % 2 == 1 {
        c.floor() as isize - (order / 2) as isize
    } else {
        (c + 0.5).floor() as isize - (order / 2) as isize
    };
    for h in 0..=order {
        let i = start + h as isize;
        wt[h] = if order == 0 {
            1.0
        } else {
            spline_weight(order, c - i as f64)
        };
        at[h] = if (0..len as isize).contains(&i) {
            i as usize
        } else if o.mode == BoundaryMode::GridConstant {
            NONE
        } else {
            let m = if matches!(o.mode, BoundaryMode::Constant | BoundaryMode::Wrap) {
                BoundaryMode::Mirror
            } else {
                o.mode
            };
            let j = map_coordinate(i as f64, len, m).floor();
            if j >= 0.0 { j as usize } else { NONE }
        };
    }
    true
}

/// Interpolates `filtered` (the spline coefficients) at the coordinates that `coord` gives for each output index.
fn transform(
    filtered: &NdArray<f64>,
    npad: usize,
    out_shape: &[usize],
    coord: impl Fn(&[usize], &mut [f64]),
    o: &InterpOptions,
) -> Result<NdArray<f64>> {
    let shape = filtered.shape().to_vec();
    let nd = shape.len();
    let data = filtered.to_vec();
    let st = strides(&shape);
    let total: usize = out_shape.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut idx = vec![0_usize; out_shape.len()];
    let mut cc = vec![0.0; nd];
    // the stencil of each axis, `taps` entries: the index (`NONE` for the constant) and the weight
    let taps = o.order + 1;
    let base: Vec<usize> = (0..nd).map(|d| d * taps).collect();
    let mut at = vec![NONE; nd * taps];
    let mut wt = vec![0.0; nd * taps];
    for _ in 0..total {
        coord(&idx, &mut cc);
        let mut constant = false;
        for d in 0..nd {
            let (a, w) = (
                &mut at[d * taps..(d + 1) * taps],
                &mut wt[d * taps..(d + 1) * taps],
            );
            if !axis_stencil(cc[d], shape[d], npad, o, a, w) {
                constant = true;
                break;
            }
        }
        if constant {
            out.push(o.cval);
        } else {
            // the products of the weights and the sum run in the order of the nested loops over the axes, the last fastest
            let mut sum = 0.0;
            let stencil = Stencil {
                nd,
                taps,
                base: &base,
                at: &at,
                wt: &wt,
                st: &st,
                data: &data,
                cval: o.cval,
            };
            stencil.walk(0, 1.0, 0, &mut sum);
            out.push(sum);
        }
        for d in (0..out_shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    NdArray::from_vec(out, out_shape)
}

/// The separable transform of a two-dimensional array none of whose stencils takes the constant inside: the sums of
/// [`Stencil::walk`], in its order, with the loops over the taps unrolled.
struct Plane<'a> {
    data: &'a [f64],
    /// The length of a row of `data`.
    row: usize,
    at: &'a [usize],
    wt: &'a [f64],
    outside: &'a [bool],
    out_shape: [usize; 2],
    cval: f64,
}

impl Plane<'_> {
    #[inline(always)]
    fn walk<const T: usize>(&self, out: &mut [f64]) {
        let [n0, n1] = self.out_shape;
        let (at, _) = self.at.as_chunks::<T>();
        let (wt, _) = self.wt.as_chunks::<T>();
        for (i, line) in out.chunks_exact_mut(n1).enumerate() {
            if self.outside[i] {
                line.fill(self.cval);
                continue;
            }
            let (a0, w0) = (&at[i], &wt[i]);
            let rows: [&[f64]; T] = a0.map(|a| &self.data[a * self.row..(a + 1) * self.row]);
            let columns = at[n0..n0 + n1].iter().zip(&wt[n0..n0 + n1]);
            for ((v, &outside), (a1, w1)) in
                line.iter_mut().zip(&self.outside[n0..n0 + n1]).zip(columns)
            {
                if outside {
                    *v = self.cval;
                    continue;
                }
                let mut sum = 0.0;
                for (values, &w) in rows.iter().zip(w0) {
                    for (&a, &u) in a1.iter().zip(w1) {
                        sum += w * u * values[a];
                    }
                }
                *v = sum;
            }
        }
    }
}

widened! {
    /// [`Plane::walk`] for the number of taps of the order.
    fn walk_plane(plane: &Plane<'_>, taps: usize, out: &mut [f64]) {
        match taps {
            1 => plane.walk::<1>(out),
            2 => plane.walk::<2>(out),
            3 => plane.walk::<3>(out),
            4 => plane.walk::<4>(out),
            5 => plane.walk::<5>(out),
            _ => plane.walk::<6>(out),
        }
    }
}

/// As [`transform`] for coordinates of which each depends on the index of its own axis only (`axis_coord(axis, index)`, as in `shift`
/// and `zoom`): the stencil of every index of every axis is worked out once, and a point only walks them.
fn transform_separable(
    filtered: &NdArray<f64>,
    npad: usize,
    out_shape: &[usize],
    axis_coord: impl Fn(usize, usize) -> f64,
    o: &InterpOptions,
) -> Result<NdArray<f64>> {
    let shape = filtered.shape().to_vec();
    let nd = shape.len();
    let data = filtered.to_vec();
    let st = strides(&shape);
    let taps = o.order + 1;
    // the tables of all axes one after the other: axis `d`, index `i` at `(axis_start[d] + i) * taps`
    let mut axis_start = Vec::with_capacity(nd);
    let mut count = 0;
    for &n in out_shape {
        axis_start.push(count);
        count += n;
    }
    let mut at = vec![NONE; count * taps];
    let mut wt = vec![0.0; count * taps];
    let mut outside = vec![false; count];
    for d in 0..nd {
        for i in 0..out_shape[d] {
            let k = axis_start[d] + i;
            let (a, w) = (
                &mut at[k * taps..(k + 1) * taps],
                &mut wt[k * taps..(k + 1) * taps],
            );
            outside[k] = !axis_stencil(axis_coord(d, i), shape[d], npad, o, a, w);
        }
    }
    let total: usize = out_shape.iter().product();
    if nd == 2 && total > 0 && !at.contains(&NONE) {
        let plane = Plane {
            data: &data,
            row: st[0],
            at: &at,
            wt: &wt,
            outside: &outside,
            out_shape: [out_shape[0], out_shape[1]],
            cval: o.cval,
        };
        let mut out = vec![0.0; total];
        walk_plane(&plane, taps, &mut out);
        return NdArray::from_vec(out, out_shape);
    }
    let mut out = Vec::with_capacity(total);
    let mut idx = vec![0_usize; nd];
    let mut base = vec![0_usize; nd];
    for _ in 0..total {
        let mut constant = false;
        for d in 0..nd {
            let k = axis_start[d] + idx[d];
            constant |= outside[k];
            base[d] = k * taps;
        }
        if constant {
            out.push(o.cval);
        } else {
            let mut sum = 0.0;
            let stencil = Stencil {
                nd,
                taps,
                base: &base,
                at: &at,
                wt: &wt,
                st: &st,
                data: &data,
                cval: o.cval,
            };
            stencil.walk(0, 1.0, 0, &mut sum);
            out.push(sum);
        }
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    NdArray::from_vec(out, out_shape)
}

/// The coefficients to interpolate (prefiltered, padded for `nearest` and `grid-constant`), and the padding.
fn prepare(input: &NdArray<f64>, o: &InterpOptions) -> Result<(NdArray<f64>, usize)> {
    if o.order > 5 {
        return Err(value_error("spline order not supported"));
    }
    if !(o.prefilter && o.order > 1) {
        return Ok((input.copy(), 0));
    }
    let npad = if matches!(o.mode, BoundaryMode::Nearest | BoundaryMode::GridConstant) {
        12
    } else {
        0
    };
    let padded = if npad == 0 {
        input.copy()
    } else {
        pad(input, npad, o)?
    };
    Ok((spline_filter(&padded, o.order, o.mode)?, npad))
}

fn pad(input: &NdArray<f64>, npad: usize, o: &InterpOptions) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let nd = shape.len();
    let new: Vec<usize> = shape.iter().map(|n| n + 2 * npad).collect();
    let src = input.to_vec();
    let st = strides(&shape);
    let total: usize = new.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut idx = vec![0_usize; nd];
    for _ in 0..total {
        let mut off = 0;
        let mut outside = false;
        for d in 0..nd {
            let i = idx[d] as isize - npad as isize;
            if o.mode == BoundaryMode::GridConstant && !(0..shape[d] as isize).contains(&i) {
                outside = true;
                break;
            }
            off += i.clamp(0, shape[d] as isize - 1) as usize * st[d];
        }
        out.push(if outside { o.cval } else { src[off] });
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < new[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    NdArray::from_vec(out, &new)
}

/// `scipy.ndimage.map_coordinates(input, coordinates, ...)`; `coordinates` has shape `(input.ndim, ...)` and the result the
/// shape of the rest.
///
/// # Errors
/// `ValueError` if the first axis of `coordinates` is not the rank of the input, or for an unsupported order.
pub fn map_coordinates(
    input: &NdArray<f64>,
    coordinates: &NdArray<f64>,
    o: &InterpOptions,
) -> Result<NdArray<f64>> {
    let nd = input.ndim();
    let cs = coordinates.shape().to_vec();
    if cs.first() != Some(&nd) {
        return Err(value_error("invalid shape for coordinate array"));
    }
    let out_shape = cs[1..].to_vec();
    let n_out: usize = out_shape.iter().product();
    let cdata = coordinates.to_vec();
    let (filtered, npad) = prepare(input, o)?;
    let ost = strides(&out_shape);
    transform(
        &filtered,
        npad,
        &out_shape,
        |idx, cc| {
            let flat: usize = idx.iter().zip(&ost).map(|(i, s)| i * s).sum();
            for (d, c) in cc.iter_mut().enumerate() {
                *c = cdata[d * n_out + flat];
            }
        },
        o,
    )
}

/// `scipy.ndimage.affine_transform(input, matrix, offset, output_shape, ...)`: the output at `o` is the input at
/// `matrix @ o + offset`. `matrix` is the rows of a square matrix.
///
/// # Errors
/// `ValueError` for a matrix or offset that does not fit the rank.
pub fn affine_transform(
    input: &NdArray<f64>,
    matrix: &[Vec<f64>],
    offset: &[f64],
    output_shape: Option<&[usize]>,
    o: &InterpOptions,
) -> Result<NdArray<f64>> {
    let nd = input.ndim();
    if matrix.len() != nd || matrix.iter().any(|r| r.len() != nd) || offset.len() != nd {
        return Err(value_error("matrix and offset do not fit the input"));
    }
    let out_shape = output_shape.map_or_else(|| input.shape().to_vec(), <[usize]>::to_vec);
    let (filtered, npad) = prepare(input, o)?;
    transform(
        &filtered,
        npad,
        &out_shape,
        |idx, cc| {
            for i in 0..nd {
                cc[i] = matrix[i]
                    .iter()
                    .zip(idx)
                    .fold(offset[i], |acc, (m, &x)| acc + m * x as f64);
            }
        },
        o,
    )
}

/// `scipy.ndimage.shift(input, shift, ...)`.
///
/// # Errors
/// `ValueError` if `shift` does not fit the rank.
pub fn shift(input: &NdArray<f64>, shift: &[f64], o: &InterpOptions) -> Result<NdArray<f64>> {
    let nd = input.ndim();
    if shift.len() != nd {
        return Err(value_error("shift does not fit the input"));
    }
    let (filtered, npad) = prepare(input, o)?;
    transform_separable(
        &filtered,
        npad,
        input.shape(),
        |d, i| i as f64 - shift[d],
        o,
    )
}

/// `scipy.ndimage.zoom(input, zoom, ..., grid_mode)`.
///
/// # Errors
/// `ValueError` if `zoom` does not fit the rank.
pub fn zoom(
    input: &NdArray<f64>,
    zoom: &[f64],
    o: &InterpOptions,
    grid_mode: bool,
) -> Result<NdArray<f64>> {
    let nd = input.ndim();
    if zoom.len() != nd {
        return Err(value_error("zoom does not fit the input"));
    }
    let out_shape: Vec<usize> = input
        .shape()
        .iter()
        .zip(zoom)
        .map(|(&n, &z)| (n as f64 * z).round_ties_even() as usize)
        .collect();
    let ratio: Vec<f64> = input
        .shape()
        .iter()
        .zip(&out_shape)
        .map(|(&i, &n)| {
            if grid_mode {
                i as f64 / n as f64
            } else if n > 1 {
                (i as f64 - 1.0) / (n as f64 - 1.0)
            } else {
                1.0
            }
        })
        .collect();
    let (filtered, npad) = prepare(input, o)?;
    transform_separable(
        &filtered,
        npad,
        &out_shape,
        |d, i| {
            if grid_mode {
                (i as f64 + 0.5) * ratio[d] - 0.5
            } else {
                i as f64 * ratio[d]
            }
        },
        o,
    )
}

/// `scipy.ndimage.rotate(input, angle, axes=(1, 0), reshape, ...)` for a two-dimensional input; `angle` is in degrees.
///
/// # Errors
/// `ValueError` unless the input is two-dimensional.
pub fn rotate(
    input: &NdArray<f64>,
    angle: f64,
    reshape: bool,
    o: &InterpOptions,
) -> Result<NdArray<f64>> {
    if input.ndim() != 2 {
        return Err(value_error("rotate needs a two-dimensional input"));
    }
    let (s, c) = angle.to_radians().sin_cos();
    let rot = [[c, s], [-s, c]];
    let (iy, ix) = (input.shape()[0] as f64, input.shape()[1] as f64);
    let out_plane: [usize; 2] = if reshape {
        let xs = [0.0, 0.0, ix, ix];
        let ys = [0.0, iy, 0.0, iy];
        let mut spans = [0.0; 2];
        for (r, span) in spans.iter_mut().enumerate() {
            let vals: Vec<f64> = (0..4)
                .map(|k| rot[r][0] * xs[k] + rot[r][1] * ys[k])
                .collect();
            let (lo, hi) = vals
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
                    (l.min(v), h.max(v))
                });
            *span = hi - lo;
        }
        [(spans[0] + 0.5) as usize, (spans[1] + 0.5) as usize]
    } else {
        [input.shape()[0], input.shape()[1]]
    };
    let out_center = [
        (out_plane[0] as f64 - 1.0) / 2.0,
        (out_plane[1] as f64 - 1.0) / 2.0,
    ];
    let in_center = [(iy - 1.0) / 2.0, (ix - 1.0) / 2.0];
    // SciPy rotates in the plane of axes (1, 0): the matrix acts on the (axis 1, axis 0) pair, and the array is transposed
    let oc = [
        rot[0][0] * out_center[0] + rot[0][1] * out_center[1],
        rot[1][0] * out_center[0] + rot[1][1] * out_center[1],
    ];
    let offset = [in_center[0] - oc[0], in_center[1] - oc[1]];
    affine_transform(
        input,
        &[vec![c, s], vec![-s, c]],
        &offset,
        Some(&out_plane),
        o,
    )
}

#[cfg(test)]
mod line_group_tests {
    use super::*;

    #[test]
    fn lines_filtered_together_have_the_bits_of_single_lines() {
        for init in [Init::Mirror, Init::Reflect, Init::Wrap] {
            for n in [2, 3, 29] {
                let ps = poles(5);
                let mut group = vec![[0.0; 8]; n];
                for (i, v) in group.as_flattened_mut().iter_mut().enumerate() {
                    *v = (i as f64 * 0.37).sin();
                }
                let single: Vec<Vec<f64>> = (0..8)
                    .map(|t| {
                        let mut line: Vec<f64> = group.iter().map(|r| r[t]).collect();
                        filter_line(&mut line, &ps, init);
                        line
                    })
                    .collect();
                filter_lines(&mut group, &ps, init);
                for (t, line) in single.iter().enumerate() {
                    for (row, v) in group.iter().zip(line) {
                        assert_eq!(row[t].to_bits(), v.to_bits());
                    }
                }
            }
        }
    }
}
