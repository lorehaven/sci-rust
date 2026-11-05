//! More of `scipy.ndimage`: grey-scale morphology over a flat rectangular footprint (`grey_erosion`, `grey_dilation`,
//! `grey_opening`, `grey_closing`, `morphological_gradient`, `morphological_laplace`, `white_tophat`, `black_tophat`), the Gaussian
//! derivative filters (`gaussian_laplace`, `gaussian_gradient_magnitude`) and more measurements (`standard_deviation`,
//! `median_labels`, `extrema`, `histogram_labels`).
//!
//! The grey-scale operations take an odd footprint: for an even one SciPy shifts the dilation by half a pixel.

use num_rs::ndarray::NdArray;

use super::filters::{BoundaryMode, gaussian_filter1d, maximum_filter, minimum_filter, strides};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn odd(size: &[usize]) -> Result<()> {
    if size.iter().any(|s| *s % 2 == 0) {
        return Err(value_error("only odd footprints are supported"));
    }
    Ok(())
}

fn zip_with(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    f: impl Fn(f64, f64) -> f64,
) -> Result<NdArray<f64>> {
    NdArray::from_vec(
        a.to_vec()
            .iter()
            .zip(b.to_vec())
            .map(|(&x, y)| f(x, y))
            .collect(),
        a.shape(),
    )
}

/// `grey_erosion(input, size)` over a flat footprint of odd `size`.
///
/// # Errors
/// `ValueError` for an even or mismatched size.
pub fn grey_erosion(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    odd(size)?;
    minimum_filter(input, size, mode, cval)
}

/// `grey_dilation(input, size)` over a flat footprint of odd `size`.
///
/// # Errors
/// As [`grey_erosion`].
pub fn grey_dilation(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    odd(size)?;
    maximum_filter(input, size, mode, cval)
}

/// `grey_opening`: erosion then dilation.
///
/// # Errors
/// As [`grey_erosion`].
pub fn grey_opening(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    grey_dilation(&grey_erosion(input, size, mode, cval)?, size, mode, cval)
}

/// `grey_closing`: dilation then erosion.
///
/// # Errors
/// As [`grey_erosion`].
pub fn grey_closing(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    grey_erosion(&grey_dilation(input, size, mode, cval)?, size, mode, cval)
}

/// `morphological_gradient`: dilation minus erosion.
///
/// # Errors
/// As [`grey_erosion`].
pub fn morphological_gradient(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    zip_with(
        &grey_dilation(input, size, mode, cval)?,
        &grey_erosion(input, size, mode, cval)?,
        |a, b| a - b,
    )
}

/// `morphological_laplace`: dilation plus erosion minus twice the input.
///
/// # Errors
/// As [`grey_erosion`].
pub fn morphological_laplace(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    let sum = zip_with(
        &grey_dilation(input, size, mode, cval)?,
        &grey_erosion(input, size, mode, cval)?,
        |a, b| a + b,
    )?;
    zip_with(&sum, input, |s, x| s - 2.0 * x)
}

/// `white_tophat`: the input minus its opening.
///
/// # Errors
/// As [`grey_erosion`].
pub fn white_tophat(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    zip_with(input, &grey_opening(input, size, mode, cval)?, |a, b| a - b)
}

/// `black_tophat`: the closing minus the input.
///
/// # Errors
/// As [`grey_erosion`].
pub fn black_tophat(
    input: &NdArray<f64>,
    size: &[usize],
    mode: BoundaryMode,
    cval: f64,
) -> Result<NdArray<f64>> {
    zip_with(&grey_closing(input, size, mode, cval)?, input, |a, b| a - b)
}

/// `gaussian_laplace(input, sigma)`: the sum of the second derivatives of the Gaussian-smoothed input along every axis.
///
/// # Errors
/// As [`gaussian_filter1d`].
pub fn gaussian_laplace(
    input: &NdArray<f64>,
    sigma: f64,
    mode: BoundaryMode,
    cval: f64,
    truncate: f64,
) -> Result<NdArray<f64>> {
    let mut total = vec![0.0; input.shape().iter().product()];
    for axis in 0..input.ndim() {
        let mut part = input.copy();
        for other in 0..input.ndim() {
            let order = if other == axis { 2 } else { 0 };
            part = gaussian_filter1d(&part, sigma, other as isize, order, mode, cval, truncate)?;
        }
        for (t, p) in total.iter_mut().zip(part.to_vec()) {
            *t += p;
        }
    }
    NdArray::from_vec(total, input.shape())
}

/// `gaussian_gradient_magnitude(input, sigma)`.
///
/// # Errors
/// As [`gaussian_filter1d`].
pub fn gaussian_gradient_magnitude(
    input: &NdArray<f64>,
    sigma: f64,
    mode: BoundaryMode,
    cval: f64,
    truncate: f64,
) -> Result<NdArray<f64>> {
    let mut total = vec![0.0; input.shape().iter().product()];
    for axis in 0..input.ndim() {
        let mut part = input.copy();
        for other in 0..input.ndim() {
            let order = usize::from(other == axis);
            part = gaussian_filter1d(&part, sigma, other as isize, order, mode, cval, truncate)?;
        }
        for (t, p) in total.iter_mut().zip(part.to_vec()) {
            *t += p * p;
        }
    }
    NdArray::from_vec(total.iter().map(|v| v.sqrt()).collect(), input.shape())
}

/// The values (and flat positions) of `input` in each of the labelled regions `index`.
fn members(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<Vec<(usize, f64)>>> {
    if input.shape() != labels.shape() {
        return Err(value_error("input and labels must have the same shape"));
    }
    let (v, l) = (input.to_vec(), labels.to_vec());
    Ok(index
        .iter()
        .map(|&i| {
            (0..v.len())
                .filter(|&k| l[k] == i as f64)
                .map(|k| (k, v[k]))
                .collect()
        })
        .collect())
}

/// `scipy.ndimage.standard_deviation(input, labels, index)`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn standard_deviation(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<f64>> {
    Ok(members(input, labels, index)?
        .iter()
        .map(|g| {
            let m = g.iter().map(|p| p.1).sum::<f64>() / g.len() as f64;
            (g.iter().map(|p| (p.1 - m).powi(2)).sum::<f64>() / g.len() as f64).sqrt()
        })
        .collect())
}

/// `scipy.ndimage.median(input, labels, index)`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn median_labels(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<f64>> {
    Ok(members(input, labels, index)?
        .iter()
        .map(|g| {
            let mut v: Vec<f64> = g.iter().map(|p| p.1).collect();
            v.sort_by(f64::total_cmp);
            let n = v.len();
            if n == 0 {
                f64::NAN
            } else if n % 2 == 1 {
                v[n / 2]
            } else {
                (v[n / 2 - 1] + v[n / 2]) / 2.0
            }
        })
        .collect())
}

/// The minimum, maximum and the positions (multi-indices, first in C order) of each of them for one region.
pub type Extrema = (f64, f64, Vec<usize>, Vec<usize>);

/// `scipy.ndimage.extrema(input, labels, index)`: for each region the minimum, the maximum and their positions.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn extrema(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<Extrema>> {
    let shape = input.shape().to_vec();
    let st = strides(&shape);
    let pos = |flat: usize| -> Vec<usize> {
        (0..shape.len())
            .map(|d| (flat / st[d]) % shape[d])
            .collect()
    };
    Ok(members(input, labels, index)?
        .iter()
        .map(|g| {
            let (mut lo, mut hi) = (g[0], g[0]);
            for &p in g {
                if p.1 < lo.1 {
                    lo = p;
                }
                if p.1 >= hi.1 {
                    hi = p;
                }
            }
            (lo.1, hi.1, pos(lo.0), pos(hi.0))
        })
        .collect())
}

/// `scipy.ndimage.histogram(input, min, max, bins, labels, index)`: the counts per bin for each region.
///
/// # Errors
/// `ValueError` for shapes that differ or no bins.
pub fn histogram_labels(
    input: &NdArray<f64>,
    min: f64,
    max: f64,
    bins: usize,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<Vec<usize>>> {
    if bins == 0 {
        return Err(value_error("bins must be positive"));
    }
    Ok(members(input, labels, index)?
        .iter()
        .map(|g| {
            let mut counts = vec![0usize; bins];
            for &(_, v) in g {
                if v >= min && v <= max {
                    let k = (((v - min) / (max - min)) * bins as f64) as usize;
                    counts[k.min(bins - 1)] += 1;
                }
            }
            counts
        })
        .collect())
}
