//! More of `scipy.ndimage`: binary structures (`generate_binary_structure`, `iterate_structure`, `binary_hit_or_miss`,
//! `binary_propagation`), generic filters (`generic_filter`, `generic_filter1d`, `minimum_filter1d`, `maximum_filter1d`,
//! `generic_gradient_magnitude`, `generic_laplace`), `geometric_transform`, `labeled_comprehension`, `maximum_position`,
//! `minimum_position`, `value_indices` and `distance_transform_bf`.

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use super::filters::{BoundaryMode, extend_index, strides};
use super::interpolation::{InterpOptions, map_coordinates};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.ndimage.generate_binary_structure(rank, connectivity)` (a 0-d `True` for rank 0): a `3 x ... x 3` structure of ones (as 0/1 values) within
/// `connectivity` city-block steps of the centre.
///
/// # Errors
/// None.
pub fn generate_binary_structure(rank: usize, connectivity: usize) -> Result<NdArray<f64>> {
    if rank < 1 {
        return NdArray::from_vec(vec![1.0], &[]);
    }
    let connectivity = connectivity.max(1);
    let shape = vec![3usize; rank];
    let total = 3usize.pow(rank as u32);
    let st = strides(&shape);
    let data: Vec<f64> = (0..total)
        .map(|flat| {
            let dist: usize = (0..rank).map(|d| ((flat / st[d]) % 3).abs_diff(1)).sum();
            f64::from(u8::from(dist <= connectivity))
        })
        .collect();
    NdArray::from_vec(data, &shape)
}

struct Grid {
    shape: Vec<usize>,
    st: Vec<usize>,
}

impl Grid {
    fn new(shape: &[usize]) -> Self {
        Self {
            shape: shape.to_vec(),
            st: strides(shape),
        }
    }

    fn size(&self) -> usize {
        self.shape.iter().product()
    }

    fn coord(&self, flat: usize, d: usize) -> usize {
        (flat / self.st[d]) % self.shape[d]
    }
}

/// The offsets of the true entries of a structure, from its centre (`size // 2`).
fn offsets_of(structure: &NdArray<f64>) -> Vec<Vec<isize>> {
    let g = Grid::new(structure.shape());
    let data = structure.to_vec();
    (0..g.size())
        .filter(|&k| data[k] != 0.0)
        .map(|k| {
            (0..g.shape.len())
                .map(|d| g.coord(k, d) as isize - (g.shape[d] / 2) as isize)
                .collect()
        })
        .collect()
}

/// One step of binary erosion (`AND` over the structure) or dilation (`OR`) with a given border value.
fn step(data: &[bool], g: &Grid, offs: &[Vec<isize>], erode: bool, border: bool) -> Vec<bool> {
    (0..data.len())
        .map(|flat| {
            let mut hit = offs.iter().map(|off| {
                let mut at = 0usize;
                for d in 0..g.shape.len() {
                    // erosion looks at x + k, dilation at x - k
                    let i = g.coord(flat, d) as isize + if erode { off[d] } else { -off[d] };
                    match extend_index(i, g.shape[d], BoundaryMode::Constant) {
                        Some(j) => at += j * g.st[d],
                        None => return border,
                    }
                }
                data[at]
            });
            if erode {
                hit.all(|b| b)
            } else {
                hit.any(|b| b)
            }
        })
        .collect()
}

fn to_bool(a: &NdArray<f64>) -> Vec<bool> {
    a.to_vec().iter().map(|v| *v != 0.0).collect()
}

fn from_bool(v: &[bool], shape: &[usize]) -> Result<NdArray<f64>> {
    NdArray::from_vec(v.iter().map(|b| f64::from(u8::from(*b))).collect(), shape)
}

/// `scipy.ndimage.iterate_structure(structure, iterations)`: the structure dilated with itself `iterations - 1` times.
///
/// # Errors
/// None for valid input.
pub fn iterate_structure(structure: &NdArray<f64>, iterations: usize) -> Result<NdArray<f64>> {
    if iterations <= 1 {
        return Ok(structure.copy());
    }
    let ni = iterations - 1;
    let sh = structure.shape().to_vec();
    let shape: Vec<usize> = sh.iter().map(|s| s + ni * (s - 1)).collect();
    let g = Grid::new(&shape);
    let sg = Grid::new(&sh);
    let sdata = structure.to_vec();
    let mut out = vec![false; g.size()];
    for k in 0..sg.size() {
        let mut at = 0;
        for d in 0..sh.len() {
            at += (ni * (sh[d] / 2) + sg.coord(k, d)) * g.st[d];
        }
        out[at] = sdata[k] != 0.0;
    }
    let offs = offsets_of(structure);
    for _ in 0..ni {
        out = step(&out, &g, &offs, false, false);
    }
    from_bool(&out, &shape)
}

/// `scipy.ndimage.binary_hit_or_miss(input, structure1, structure2)`; the default structures are the cross and its complement.
///
/// # Errors
/// `ValueError` if a structure has a different rank from the input.
pub fn binary_hit_or_miss(
    input: &NdArray<f64>,
    structure1: Option<&NdArray<f64>>,
    structure2: Option<&NdArray<f64>>,
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let default = generate_binary_structure(shape.len(), 1)?;
    let s1 = structure1.unwrap_or(&default);
    let comp;
    let s2 = if let Some(s) = structure2 {
        s
    } else {
        comp = NdArray::from_vec(
            s1.to_vec()
                .iter()
                .map(|v| f64::from(u8::from(*v == 0.0)))
                .collect(),
            s1.shape(),
        )?;
        &comp
    };
    if s1.ndim() != shape.len() || s2.ndim() != shape.len() {
        return Err(value_error(
            "structure and input must have same dimensionality",
        ));
    }
    let g = Grid::new(&shape);
    let data = to_bool(input);
    let hit = step(&data, &g, &offsets_of(s1), true, false);
    let inv: Vec<bool> = data.iter().map(|b| !b).collect();
    let miss = step(&inv, &g, &offsets_of(s2), true, true);
    let out: Vec<bool> = hit.iter().zip(&miss).map(|(a, b)| *a && *b).collect();
    from_bool(&out, &shape)
}

/// `scipy.ndimage.binary_propagation(input, structure, mask)`: dilation repeated until nothing changes, restricted to `mask`.
///
/// # Errors
/// `ValueError` for a structure or mask that does not fit the input.
pub fn binary_propagation(
    input: &NdArray<f64>,
    structure: Option<&NdArray<f64>>,
    mask: Option<&NdArray<f64>>,
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let default = generate_binary_structure(shape.len(), 1)?;
    let s = structure.unwrap_or(&default);
    if s.ndim() != shape.len() || mask.is_some_and(|m| m.shape() != shape.as_slice()) {
        return Err(value_error("structure and mask must match the input"));
    }
    let g = Grid::new(&shape);
    let offs = offsets_of(s);
    let mask = mask.map(to_bool);
    let mut cur = to_bool(input);
    loop {
        let mut next = step(&cur, &g, &offs, false, false);
        if let Some(m) = &mask {
            for (n, mv) in next.iter_mut().zip(m) {
                *n = *n && *mv;
            }
        }
        if next == cur {
            return from_bool(&cur, &shape);
        }
        cur = next;
    }
}

fn axis_of(axis: isize, ndim: usize) -> Result<usize> {
    let a = if axis < 0 { axis + ndim as isize } else { axis };
    if a < 0 || a >= ndim as isize {
        return Err(NumError::new(
            ErrorKind::Axis,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        ));
    }
    Ok(a as usize)
}

/// `scipy.ndimage.generic_filter(input, function, size, footprint, mode, cval)`: `function` receives the values under the
/// footprint (in C order of the footprint) and returns the output value.
///
/// # Errors
/// `ValueError` for sizes that do not fit the input or a footprint that does not match `size`.
pub fn generic_filter(
    input: &NdArray<f64>,
    mut function: impl FnMut(&[f64]) -> f64,
    size: &[usize],
    footprint: Option<&[bool]>,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    if size.len() != shape.len() || size.contains(&0) {
        return Err(value_error("sizes must have one positive entry per axis"));
    }
    let g = Grid::new(&shape);
    let wg = Grid::new(size);
    if footprint.is_some_and(|f| f.len() != wg.size()) {
        return Err(value_error("footprint must match size"));
    }
    let active: Vec<usize> = (0..wg.size())
        .filter(|&k| footprint.is_none_or(|f| f[k]))
        .collect();
    let data = input.to_vec();
    let mut window = vec![0.0; active.len()];
    let out: Vec<f64> = (0..data.len())
        .map(|flat| {
            for (slot, &wk) in window.iter_mut().zip(&active) {
                let mut at = 0usize;
                let mut inside = true;
                for d in 0..shape.len() {
                    let i = g.coord(flat, d) as isize + wg.coord(wk, d) as isize
                        - (size[d] / 2) as isize;
                    match extend_index(i, shape[d], mode) {
                        Some(j) => at += j * g.st[d],
                        None => inside = false,
                    }
                }
                *slot = if inside { data[at] } else { cval };
            }
            function(&window)
        })
        .collect();
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.generic_filter1d(input, function, filter_size, axis, mode, cval, origin)`: `function(line, out)` gets each
/// line extended by `filter_size - 1` samples and fills the output line.
///
/// # Errors
/// `ValueError` for a zero filter size; `AxisError`.
pub fn generic_filter1d(
    input: &NdArray<f64>,
    mut function: impl FnMut(&[f64], &mut [f64]),
    filter_size: usize,
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
    origin: isize,
) -> Result<NdArray<f64>> {
    if filter_size < 1 {
        return Err(value_error("incorrect filter size"));
    }
    if origin < -((filter_size / 2) as isize) || origin > ((filter_size - 1) / 2) as isize {
        return Err(value_error("invalid origin"));
    }
    let shape = input.shape().to_vec();
    let ax = axis_of(axis, shape.len())?;
    let g = Grid::new(&shape);
    let n = shape[ax];
    let left = (filter_size / 2) as isize + origin;
    let data = input.to_vec();
    let mut out = vec![0.0; data.len()];
    let mut ext = vec![0.0; n + filter_size - 1];
    let mut line_out = vec![0.0; n];
    for base in 0..data.len() {
        if g.coord(base, ax) != 0 {
            continue;
        }
        for (e, slot) in ext.iter_mut().enumerate() {
            let i = e as isize - left;
            *slot = extend_index(i, n, mode).map_or(cval, |j| data[base + j * g.st[ax]]);
        }
        function(&ext, &mut line_out);
        for (j, v) in line_out.iter().enumerate() {
            out[base + j * g.st[ax]] = *v;
        }
    }
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.minimum_filter1d(input, size, axis, mode, cval, origin)`.
///
/// # Errors
/// As [`generic_filter1d`].
pub fn minimum_filter1d(
    input: &NdArray<f64>,
    size: usize,
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
    origin: isize,
) -> Result<NdArray<f64>> {
    generic_filter1d(
        input,
        |line, out| {
            for (j, o) in out.iter_mut().enumerate() {
                *o = line[j..j + size]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
            }
        },
        size,
        axis,
        mode,
        cval,
        origin,
    )
}

/// `scipy.ndimage.maximum_filter1d(input, size, axis, mode, cval, origin)`.
///
/// # Errors
/// As [`generic_filter1d`].
pub fn maximum_filter1d(
    input: &NdArray<f64>,
    size: usize,
    axis: isize,
    mode: BoundaryMode,
    cval: f64,
    origin: isize,
) -> Result<NdArray<f64>> {
    generic_filter1d(
        input,
        |line, out| {
            for (j, o) in out.iter_mut().enumerate() {
                *o = line[j..j + size]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
            }
        },
        size,
        axis,
        mode,
        cval,
        origin,
    )
}

/// `scipy.ndimage.generic_gradient_magnitude(input, derivative, mode, cval)`: the root of the sum of squares of the derivatives
/// along every axis; `derivative(input, axis, mode, cval)` is a derivative filter such as `sobel`.
///
/// # Errors
/// Whatever `derivative` returns.
pub fn generic_gradient_magnitude(
    input: &NdArray<f64>,
    derivative: impl Fn(&NdArray<f64>, isize, BoundaryMode, f64) -> Result<NdArray<f64>>,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let mut total = vec![0.0; input.size()];
    for axis in 0..input.ndim() {
        let d = derivative(input, axis as isize, mode, cval)?.to_vec();
        for (t, v) in total.iter_mut().zip(d) {
            *t += v * v;
        }
    }
    if input.ndim() == 0 {
        return Ok(input.copy());
    }
    NdArray::from_vec(total.into_iter().map(f64::sqrt).collect(), input.shape())
}

/// `scipy.ndimage.generic_laplace(input, derivative2, mode, cval)`: the sum of the second derivatives along every axis.
///
/// # Errors
/// Whatever `derivative2` returns.
pub fn generic_laplace(
    input: &NdArray<f64>,
    derivative2: impl Fn(&NdArray<f64>, isize, BoundaryMode, f64) -> Result<NdArray<f64>>,
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let mut total = vec![0.0; input.size()];
    for axis in 0..input.ndim() {
        for (t, v) in total
            .iter_mut()
            .zip(derivative2(input, axis as isize, mode, cval)?.to_vec())
        {
            *t += v;
        }
    }
    NdArray::from_vec(total, input.shape())
}

/// `scipy.ndimage.geometric_transform(input, mapping, ...)`: the output at each index is the input interpolated at `mapping(index)`.
///
/// # Errors
/// `ValueError` if `mapping` returns the wrong number of coordinates, or for an unsupported order.
pub fn geometric_transform(
    input: &NdArray<f64>,
    mut mapping: impl FnMut(&[usize]) -> Vec<f64>,
    o: &InterpOptions,
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let nd = shape.len();
    let g = Grid::new(&shape);
    let n = g.size();
    let mut coords = vec![0.0; nd * n];
    let mut idx = vec![0usize; nd];
    for flat in 0..n {
        for (d, slot) in idx.iter_mut().enumerate() {
            *slot = g.coord(flat, d);
        }
        let m = mapping(&idx);
        if m.len() != nd {
            return Err(value_error("mapping must return one coordinate per axis"));
        }
        for (d, v) in m.into_iter().enumerate() {
            coords[d * n + flat] = v;
        }
    }
    let mut cshape = vec![nd];
    cshape.extend_from_slice(&shape);
    map_coordinates(input, &NdArray::from_vec(coords, &cshape)?, o)
}

/// `scipy.ndimage.labeled_comprehension(input, labels, index, func, out_dtype, default)`: `func` applied to the values of each
/// label in `index` (`default` for a label with no values).
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn labeled_comprehension(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
    mut func: impl FnMut(&[f64]) -> f64,
    default: f64,
) -> Result<Vec<f64>> {
    if input.shape() != labels.shape() {
        return Err(value_error("input and labels must have the same shape"));
    }
    let (v, l) = (input.to_vec(), labels.to_vec());
    Ok(index
        .iter()
        .map(|&i| {
            let g: Vec<f64> = v
                .iter()
                .zip(&l)
                .filter(|(_, lv)| **lv == i as f64)
                .map(|(x, _)| *x)
                .collect();
            if g.is_empty() { default } else { func(&g) }
        })
        .collect())
}

fn position_of(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
    max: bool,
) -> Result<Vec<Vec<usize>>> {
    if input.shape() != labels.shape() {
        return Err(value_error("input and labels must have the same shape"));
    }
    let g = Grid::new(input.shape());
    let (v, l) = (input.to_vec(), labels.to_vec());
    Ok(index
        .iter()
        .map(|&i| {
            let mut best: Option<usize> = None;
            for k in 0..v.len() {
                if l[k] != i as f64 {
                    continue;
                }
                best = match best {
                    None => Some(k),
                    Some(b) if (max && v[k] >= v[b]) || (!max && v[k] < v[b]) => Some(k),
                    keep => keep,
                };
            }
            best.map_or_else(Vec::new, |b| {
                (0..g.shape.len()).map(|d| g.coord(b, d)).collect()
            })
        })
        .collect())
}

/// `scipy.ndimage.maximum_position(input, labels, index)`: the position of the (first) maximum of each label.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn maximum_position(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<Vec<usize>>> {
    position_of(input, labels, index, true)
}

/// `scipy.ndimage.minimum_position(input, labels, index)`: the position of the (first) minimum of each label.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn minimum_position(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<Vec<usize>>> {
    position_of(input, labels, index, false)
}

/// The indices of each value of an array, as returned by [`value_indices`]: the value and, per axis, the positions where it occurs.
pub type ValueIndices = Vec<(f64, Vec<Vec<usize>>)>;

/// `scipy.ndimage.value_indices(arr, ignore_value)`: for each distinct value (ascending) the index arrays, one per axis, of
/// where it occurs.
#[must_use]
pub fn value_indices(arr: &NdArray<f64>, ignore_value: Option<f64>) -> ValueIndices {
    let g = Grid::new(arr.shape());
    let v = arr.to_vec();
    let mut order: Vec<usize> = (0..v.len())
        .filter(|&k| ignore_value.is_none_or(|iv| v[k] != iv))
        .collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
    let mut out: ValueIndices = Vec::new();
    for k in order {
        if out.last().is_none_or(|(val, _)| *val != v[k]) {
            out.push((v[k], vec![Vec::new(); g.shape.len()]));
        }
        let last = out.last_mut().map(|e| &mut e.1);
        if let Some(axes) = last {
            for (d, a) in axes.iter_mut().enumerate() {
                a.push(g.coord(k, d));
            }
        }
    }
    out
}

/// The metric of [`distance_transform_bf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DistanceMetric {
    /// Euclidean.
    #[default]
    Euclidean,
    /// City block (taxicab).
    CityBlock,
    /// Chessboard.
    Chessboard,
}

/// `scipy.ndimage.distance_transform_bf(input, metric)`: the distance of each non-zero element to the nearest zero, by brute force.
///
/// # Errors
/// `ValueError` if there is no zero element.
pub fn distance_transform_bf(input: &NdArray<f64>, metric: DistanceMetric) -> Result<NdArray<f64>> {
    let g = Grid::new(input.shape());
    let v = input.to_vec();
    let zeros: Vec<usize> = (0..v.len()).filter(|&k| v[k] == 0.0).collect();
    if zeros.is_empty() {
        return Err(value_error("the input has no background (zero) element"));
    }
    let out: Vec<f64> = (0..v.len())
        .map(|k| {
            if v[k] == 0.0 {
                return 0.0;
            }
            zeros
                .iter()
                .map(|&z| {
                    let diffs =
                        (0..g.shape.len()).map(|d| g.coord(k, d).abs_diff(g.coord(z, d)) as f64);
                    match metric {
                        DistanceMetric::Euclidean => diffs.map(|x| x * x).sum::<f64>().sqrt(),
                        DistanceMetric::CityBlock => diffs.sum(),
                        DistanceMetric::Chessboard => diffs.fold(0.0, f64::max),
                    }
                })
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    NdArray::from_vec(out, input.shape())
}

/// `scipy.ndimage.distance_transform_cdt(input, metric)`: the chamfer distance of each non-zero element to the nearest zero for
/// the `chessboard` or `taxicab` metric (the integer distances are exact, so they come from the brute-force search). An input
/// without zeros gives `-1` everywhere, as in SciPy.
///
/// # Errors
/// As [`distance_transform_bf`].
pub fn distance_transform_cdt(
    input: &NdArray<f64>,
    metric: DistanceMetric,
) -> Result<NdArray<f64>> {
    let v = input.to_vec();
    if !v.contains(&0.0) {
        return NdArray::from_vec(vec![-1.0; v.len()], input.shape());
    }
    let metric = match metric {
        DistanceMetric::Chessboard => DistanceMetric::Chessboard,
        _ => DistanceMetric::CityBlock,
    };
    distance_transform_bf(input, metric)
}

/// `scipy.ndimage.vectorized_filter(input, function, size, mode, cval)`: applies `function` to the window around every element.
/// SciPy hands the function all the windows at once and reduces over the last axis; for a reducing function the result is that of
/// [`generic_filter`], which this calls.
///
/// # Errors
/// As [`generic_filter`].
pub fn vectorized_filter(
    input: &NdArray<f64>,
    function: impl FnMut(&[f64]) -> f64,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    generic_filter(input, function, size, None, mode, cval)
}

/// `scipy.ndimage.watershed_ift(input, markers, structure)`: the watershed by the image foresting transform.
///
/// `input` holds unsigned integers up to 65535 (SciPy accepts `uint8` and `uint16` only); the label of a marker
/// (positive, or negative for a marker that floods after the positive ones) spreads to its neighbours at the cost
/// of the largest absolute difference of `input` along the path. The flood follows the C implementation: a bucket
/// queue per cost with last-in first-out order for positive labels and first-in first-out for negative ones, positive
/// labels first, and neighbours taken through flat offsets of the structure (so that they wrap across rows).
///
/// # Errors
/// `RuntimeError` for shapes that differ, `TypeError` for values that are not unsigned 16-bit integers, `ValueError` for
/// a non-integral marker or a `structure` that is not of size 3 in every dimension.
pub fn watershed_ift(
    input: &NdArray<f64>,
    markers: &NdArray<f64>,
    structure: Option<&NdArray<f64>>,
) -> Result<NdArray<f64>> {
    use std::collections::{BTreeMap, VecDeque};
    if input.shape() != markers.shape() {
        return Err(NumError::new(
            ErrorKind::Runtime,
            "input and markers must have the same shape",
        ));
    }
    let shape = input.shape().to_vec();
    let rank = shape.len();
    let data = input.to_vec();
    if data
        .iter()
        .any(|v| v.fract() != 0.0 || *v < 0.0 || *v > 65535.0)
    {
        return Err(NumError::new(
            ErrorKind::Type,
            "only 8 and 16 unsigned inputs are supported",
        ));
    }
    let mk = markers.to_vec();
    if mk.iter().any(|v| v.fract() != 0.0) {
        return Err(value_error("markers must be integers"));
    }
    let default = generate_binary_structure(rank, 1)?;
    let st = structure.unwrap_or(&default);
    if st.ndim() != rank || st.shape().iter().any(|&s| s != 3) {
        return Err(value_error("structure dimensions must be equal to 3"));
    }
    let strd = strides(&shape);
    let st_strides = strides(st.shape());
    let st_vals = st.to_vec();
    let mut offsets: Vec<i64> = Vec::new();
    for (flat, v) in st_vals.iter().enumerate() {
        if *v == 0.0 || flat == (st_vals.len() - 1) / 2 && st_vals.len() % 2 == 1 {
            continue;
        }
        let mut rem = flat;
        let mut off = 0_i64;
        for d in 0..rank {
            let c = (rem / st_strides[d]) as i64 - 1;
            rem %= st_strides[d];
            off += c * strd[d] as i64;
        }
        offsets.push(off);
    }
    offsets.reverse();
    let n = data.len();
    let mut cost = vec![i64::MAX; n];
    let mut out = vec![0.0_f64; n];
    let mut done = vec![false; n];
    let mut pos: BTreeMap<i64, VecDeque<usize>> = BTreeMap::new();
    let mut neg: BTreeMap<i64, VecDeque<usize>> = BTreeMap::new();
    for i in 0..n {
        if mk[i] != 0.0 {
            cost[i] = 0;
            out[i] = mk[i];
            if mk[i] < 0.0 {
                neg.entry(0).or_default().push_back(i);
            } else {
                pos.entry(0).or_default().push_back(i);
            }
        }
    }
    let first =
        |m: &BTreeMap<i64, VecDeque<usize>>| m.iter().find(|(_, v)| !v.is_empty()).map(|(k, _)| *k);
    loop {
        let (cp, cn) = (first(&pos), first(&neg));
        let take_pos = match (cp, cn) {
            (None, None) => break,
            (Some(a), Some(b)) => a <= b,
            (Some(_), None) => true,
            (None, Some(_)) => false,
        };
        let (c, i) = if take_pos {
            let a = cp.unwrap_or(0);
            (a, pos.get_mut(&a).and_then(VecDeque::pop_back).unwrap_or(0))
        } else {
            let b = cn.unwrap_or(0);
            (
                b,
                neg.get_mut(&b).and_then(VecDeque::pop_front).unwrap_or(0),
            )
        };
        if done[i] {
            continue;
        }
        done[i] = true;
        for &o in &offsets {
            let j = i as i64 + o;
            if j < 0 || j >= n as i64 {
                continue;
            }
            let j = j as usize;
            if done[j] {
                continue;
            }
            let d = (data[j] - data[i]).abs() as i64;
            let nc = c.max(d);
            if nc < cost[j] {
                cost[j] = nc;
                out[j] = out[i];
                if out[i] < 0.0 {
                    neg.entry(nc).or_default().push_back(j);
                } else {
                    pos.entry(nc).or_default().push_back(j);
                }
            }
        }
    }
    NdArray::from_vec(out, &shape)
}
