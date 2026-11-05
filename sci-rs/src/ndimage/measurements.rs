//! Labelling and measurements: `label`, `binary_erosion`/`dilation`/`opening`/`closing`/`fill_holes`, `distance_transform_edt`, the
//! per-label statistics.

use num_rs::ndarray::NdArray;

use super::filters::{BoundaryMode, extend_index, strides};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The neighbourhood offsets of a structuring element of connectivity `connectivity` (1 for the cross, `ndim` for the full cube).
fn offsets(ndim: usize, connectivity: usize) -> Vec<Vec<isize>> {
    let total = 3usize.pow(ndim as u32);
    (0..total)
        .filter_map(|code| {
            let off: Vec<isize> = (0..ndim)
                .map(|d| ((code / 3usize.pow(d as u32)) % 3) as isize - 1)
                .collect();
            let nonzero = off.iter().filter(|v| **v != 0).count();
            (nonzero > 0 && nonzero <= connectivity).then_some(off)
        })
        .collect()
}

/// `scipy.ndimage.label(input, structure)`: the connected components of the non-zero elements, numbered from 1 in order of their
/// first element. `connectivity` is the maximum number of axes in which a neighbour may differ (1 for the default cross structure).
/// Returns the labels and their number.
///
/// # Errors
/// `ValueError` for a connectivity of zero or above the number of dimensions.
pub fn label(input: &NdArray<f64>, connectivity: usize) -> Result<(NdArray<f64>, usize)> {
    let shape = input.shape().to_vec();
    if connectivity == 0 || connectivity > shape.len().max(1) {
        return Err(value_error(
            "connectivity must be between 1 and the number of dimensions",
        ));
    }
    let data = input.to_vec();
    let st = strides(&shape);
    let offs = offsets(shape.len(), connectivity);
    let mut labels = vec![0usize; data.len()];
    let mut next = 0usize;
    for start in 0..data.len() {
        if data[start] == 0.0 || labels[start] != 0 {
            continue;
        }
        next += 1;
        labels[start] = next;
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            for off in &offs {
                let mut at = 0usize;
                let mut ok = true;
                for d in 0..shape.len() {
                    let i = ((cur / st[d]) % shape[d]) as isize + off[d];
                    if i < 0 || i >= shape[d] as isize {
                        ok = false;
                        break;
                    }
                    at += i as usize * st[d];
                }
                if ok && data[at] != 0.0 && labels[at] == 0 {
                    labels[at] = next;
                    stack.push(at);
                }
            }
        }
    }
    Ok((
        NdArray::from_vec(labels.iter().map(|&l| l as f64).collect(), &shape)?,
        next,
    ))
}

fn morph(
    input: &NdArray<f64>,
    connectivity: usize,
    erode: bool,
    border_value: bool,
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let data = input.to_vec();
    let st = strides(&shape);
    let mut offs = offsets(shape.len(), connectivity);
    offs.push(vec![0; shape.len()]);
    let out: Vec<f64> = (0..data.len())
        .map(|flat| {
            let mut hit = offs.iter().map(|off| {
                let mut at = 0usize;
                for d in 0..shape.len() {
                    let i = ((flat / st[d]) % shape[d]) as isize + off[d];
                    match extend_index(i, shape[d], BoundaryMode::Constant) {
                        Some(j) => at += j * st[d],
                        None => return border_value,
                    }
                }
                data[at] != 0.0
            });
            let v = if erode {
                hit.all(|b| b)
            } else {
                hit.any(|b| b)
            };
            f64::from(u8::from(v))
        })
        .collect();
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.binary_erosion(input, structure, border_value=0)` with a cross (`connectivity` 1) or full structure.
///
/// # Errors
/// None for valid input.
pub fn binary_erosion(input: &NdArray<f64>, connectivity: usize) -> Result<NdArray<f64>> {
    morph(input, connectivity, true, false)
}

/// `scipy.ndimage.binary_dilation(input, structure)`.
///
/// # Errors
/// None for valid input.
pub fn binary_dilation(input: &NdArray<f64>, connectivity: usize) -> Result<NdArray<f64>> {
    morph(input, connectivity, false, false)
}

/// `scipy.ndimage.binary_opening(input, structure)`.
///
/// # Errors
/// None for valid input.
pub fn binary_opening(input: &NdArray<f64>, connectivity: usize) -> Result<NdArray<f64>> {
    binary_dilation(&binary_erosion(input, connectivity)?, connectivity)
}

/// `scipy.ndimage.binary_closing(input, structure)`.
///
/// # Errors
/// None for valid input.
pub fn binary_closing(input: &NdArray<f64>, connectivity: usize) -> Result<NdArray<f64>> {
    binary_erosion(&binary_dilation(input, connectivity)?, connectivity)
}

/// `scipy.ndimage.binary_fill_holes(input)`: fills the regions of zeros not connected (by the cross structure) to the border.
///
/// # Errors
/// None for valid input.
pub fn binary_fill_holes(input: &NdArray<f64>) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let data = input.to_vec();
    let inverted = NdArray::from_vec(
        data.iter()
            .map(|v| f64::from(u8::from(*v == 0.0)))
            .collect(),
        &shape,
    )?;
    let (lab, _) = label(&inverted, 1)?;
    let labels = lab.to_vec();
    let st = strides(&shape);
    let mut border = std::collections::BTreeSet::new();
    for (flat, &l) in labels.iter().enumerate() {
        if l != 0.0
            && (0..shape.len()).any(|d| {
                let i = (flat / st[d]) % shape[d];
                i == 0 || i == shape[d] - 1
            })
        {
            border.insert(l as usize);
        }
    }
    let out: Vec<f64> = data
        .iter()
        .zip(&labels)
        .map(|(v, &l)| {
            if *v != 0.0 || (l != 0.0 && !border.contains(&(l as usize))) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.distance_transform_edt(input)`: the Euclidean distance of every non-zero element to the nearest zero.
///
/// # Errors
/// None for valid input.
pub fn distance_transform_edt(input: &NdArray<f64>) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let data = input.to_vec();
    let st = strides(&shape);
    let zeros: Vec<Vec<f64>> = (0..data.len())
        .filter(|&f| data[f] == 0.0)
        .map(|f| {
            (0..shape.len())
                .map(|d| ((f / st[d]) % shape[d]) as f64)
                .collect()
        })
        .collect();
    let out: Vec<f64> = (0..data.len())
        .map(|f| {
            if data[f] == 0.0 {
                return 0.0;
            }
            let p: Vec<f64> = (0..shape.len())
                .map(|d| ((f / st[d]) % shape[d]) as f64)
                .collect();
            zeros
                .iter()
                .map(|z| p.iter().zip(z).map(|(a, b)| (a - b) * (a - b)).sum::<f64>())
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .collect();
    NdArray::from_vec(out, &shape)
}

/// Gathers the values of every label `1..=n` (`labels` must be integer valued).
fn groups(input: &NdArray<f64>, labels: &NdArray<f64>, index: &[usize]) -> Result<Vec<Vec<f64>>> {
    if input.shape() != labels.shape() {
        return Err(value_error("input and labels must have the same shape"));
    }
    let (a, l) = (input.to_vec(), labels.to_vec());
    Ok(index
        .iter()
        .map(|&i| {
            a.iter()
                .zip(&l)
                .filter(|(_, lv)| **lv == i as f64)
                .map(|(v, _)| *v)
                .collect()
        })
        .collect())
}

/// `scipy.ndimage.sum(input, labels, index)`: the sum of the values of each label.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn sum_labels(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<f64>> {
    Ok(groups(input, labels, index)?
        .iter()
        .map(|g| g.iter().sum())
        .collect())
}

/// `scipy.ndimage.mean(input, labels, index)`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn mean_labels(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<f64>> {
    Ok(groups(input, labels, index)?
        .iter()
        .map(|g| g.iter().sum::<f64>() / g.len() as f64)
        .collect())
}

/// `scipy.ndimage.variance(input, labels, index)`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn variance_labels(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<f64>> {
    Ok(groups(input, labels, index)?
        .iter()
        .map(|g| {
            let m = g.iter().sum::<f64>() / g.len() as f64;
            g.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / g.len() as f64
        })
        .collect())
}

/// `scipy.ndimage.minimum(input, labels, index)`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn minimum_labels(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<f64>> {
    Ok(groups(input, labels, index)?
        .iter()
        .map(|g| g.iter().copied().fold(f64::INFINITY, f64::min))
        .collect())
}

/// `scipy.ndimage.maximum(input, labels, index)`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn maximum_labels(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<f64>> {
    Ok(groups(input, labels, index)?
        .iter()
        .map(|g| g.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        .collect())
}

/// `scipy.ndimage.center_of_mass(input, labels, index)`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn center_of_mass(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<Vec<Vec<f64>>> {
    if input.shape() != labels.shape() {
        return Err(value_error("input and labels must have the same shape"));
    }
    let shape = input.shape().to_vec();
    let st = strides(&shape);
    let (a, l) = (input.to_vec(), labels.to_vec());
    Ok(index
        .iter()
        .map(|&i| {
            let members: Vec<usize> = (0..a.len()).filter(|&f| l[f] == i as f64).collect();
            let total: f64 = members.iter().map(|&f| a[f]).sum();
            (0..shape.len())
                .map(|d| {
                    members
                        .iter()
                        .map(|&f| a[f] * ((f / st[d]) % shape[d]) as f64)
                        .sum::<f64>()
                        / total
                })
                .collect()
        })
        .collect())
}

/// `scipy.ndimage.find_objects(input)`: the bounding slices `(start, stop)` per axis of each label.
#[must_use]
pub fn find_objects(labels: &NdArray<f64>, max_label: usize) -> Vec<Option<Vec<(usize, usize)>>> {
    let shape = labels.shape().to_vec();
    let st = strides(&shape);
    let l = labels.to_vec();
    (1..=max_label)
        .map(|lab| {
            let members: Vec<usize> = (0..l.len()).filter(|&f| l[f] == lab as f64).collect();
            if members.is_empty() {
                return None;
            }
            Some(
                (0..shape.len())
                    .map(|d| {
                        let idx: Vec<usize> =
                            members.iter().map(|&f| (f / st[d]) % shape[d]).collect();
                        (
                            *idx.iter().min().unwrap_or(&0),
                            idx.iter().max().unwrap_or(&0) + 1,
                        )
                    })
                    .collect(),
            )
        })
        .collect()
}
