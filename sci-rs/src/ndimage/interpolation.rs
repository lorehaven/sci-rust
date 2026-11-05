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
    let n = c.len();
    if n < 2 {
        return;
    }
    let mut gain = 1.0;
    for &z in poles {
        gain *= (1.0 - z) * (1.0 - 1.0 / z);
    }
    for v in c.iter_mut() {
        *v *= gain;
    }
    for &z in poles {
        // the causal initialisation
        match init {
            Init::Mirror => {
                let z_n_1 = z.powi(n as i32 - 1);
                let mut z_i = z;
                c[0] += z_n_1 * c[n - 1];
                for i in 1..n - 1 {
                    c[0] += z_i * (c[i] + z_n_1 * c[n - 1 - i]);
                    z_i *= z;
                }
                c[0] /= 1.0 - z_n_1 * z_n_1;
            }
            Init::Reflect => {
                // the sum over the reflected, periodic extension: period 2n, symmetric about -1/2
                let z_n = z.powi(n as i32);
                let mut sum = c[0];
                let mut z_k = 1.0;
                for k in 1..=n {
                    z_k *= z;
                    sum += z_k * c[k - 1];
                }
                let mut z_k = z_n;
                for j in (1..n).rev() {
                    z_k *= z;
                    sum += z_k * c[j];
                }
                c[0] = sum / (1.0 - z_n * z_n);
            }
            Init::Wrap => {
                let mut z_i = z;
                for i in 1..n {
                    c[0] += z_i * c[n - i];
                    z_i *= z;
                }
                c[0] /= 1.0 - z_i;
            }
        }
        for i in 1..n {
            c[i] += z * c[i - 1];
        }
        // the anticausal initialisation
        match init {
            Init::Mirror => c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0),
            Init::Reflect => c[n - 1] *= z / (z - 1.0),
            Init::Wrap => {
                let mut z_i = z;
                for i in 0..n - 1 {
                    c[n - 1] += z_i * c[i];
                    z_i *= z;
                }
                c[n - 1] *= z / (z_i - 1.0);
            }
        }
        for i in (0..n - 1).rev() {
            c[i] = z * (c[i + 1] - c[i]);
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
    let mut line = vec![0.0; n];
    for base in 0..total {
        if (base / step) % n != 0 {
            continue;
        }
        for i in 0..n {
            line[i] = data[base + i * step];
        }
        filter_line(&mut line, &ps, init);
        for i in 0..n {
            data[base + i * step] = line[i];
        }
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
    let order = o.order;
    // the stencil of each axis: (index or None for cval, weight)
    let mut stencil: Vec<Vec<(Option<usize>, f64)>> = vec![Vec::new(); nd];
    for _ in 0..total {
        coord(&idx, &mut cc);
        let mut constant = false;
        for d in 0..nd {
            let len = shape[d];
            let mut c = cc[d] + npad as f64;
            if o.mode != BoundaryMode::GridConstant {
                c = map_coordinate(c, len, o.mode);
            }
            if !(c > -1.0 || o.mode == BoundaryMode::GridConstant) || c.is_nan() {
                constant = true;
                break;
            }
            let start = if order % 2 == 1 {
                c.floor() as isize - (order / 2) as isize
            } else {
                (c + 0.5).floor() as isize - (order / 2) as isize
            };
            stencil[d].clear();
            for h in 0..=order {
                let i = start + h as isize;
                let w = if order == 0 {
                    1.0
                } else {
                    bspline(order, c - i as f64)
                };
                let at = if (0..len as isize).contains(&i) {
                    Some(i as usize)
                } else if o.mode == BoundaryMode::GridConstant {
                    None
                } else {
                    let m = if matches!(o.mode, BoundaryMode::Constant | BoundaryMode::Wrap) {
                        BoundaryMode::Mirror
                    } else {
                        o.mode
                    };
                    let j = map_coordinate(i as f64, len, m).floor();
                    (j >= 0.0).then_some(j as usize)
                };
                stencil[d].push((at, w));
            }
        }
        if constant {
            out.push(o.cval);
        } else {
            let mut total_sum = 0.0;
            let mut pick = vec![0_usize; nd];
            loop {
                let mut w = 1.0;
                let mut off = Some(0_usize);
                for d in 0..nd {
                    let (at, wd) = stencil[d][pick[d]];
                    w *= wd;
                    off = match (off, at) {
                        (Some(acc), Some(i)) => Some(acc + i * st[d]),
                        _ => None,
                    };
                }
                total_sum += w * off.map_or(o.cval, |k| data[k]);
                let mut d = nd;
                let mut done = true;
                while d > 0 {
                    d -= 1;
                    pick[d] += 1;
                    if pick[d] <= order {
                        done = false;
                        break;
                    }
                    pick[d] = 0;
                }
                if done {
                    break;
                }
            }
            out.push(total_sum);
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
    transform(
        &filtered,
        npad,
        input.shape(),
        |idx, cc| {
            for i in 0..nd {
                cc[i] = idx[i] as f64 - shift[i];
            }
        },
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
    transform(
        &filtered,
        npad,
        &out_shape,
        |idx, cc| {
            for i in 0..nd {
                cc[i] = if grid_mode {
                    (idx[i] as f64 + 0.5) * ratio[i] - 0.5
                } else {
                    idx[i] as f64 * ratio[i]
                };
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
