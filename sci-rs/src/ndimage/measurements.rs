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
    let nd = shape.len();
    // One scan with a union-find: every element is joined to the neighbours that come before it in the scan (those whose offset is
    // negative in the first axis it differs in). A root is always the smallest index of its component, which is the first element of
    // it in the scan; the components are then numbered in the order of those.
    let before: Vec<(Vec<isize>, isize)> = offsets(nd, connectivity)
        .into_iter()
        .filter(|off| off.iter().find(|v| **v != 0).is_some_and(|v| *v < 0))
        .map(|off| {
            let delta = off.iter().zip(&st).map(|(o, s)| o * *s as isize).sum();
            (off, delta)
        })
        .collect();
    let mut parent: Vec<usize> = (0..data.len()).collect();
    let find = |parent: &mut Vec<usize>, mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    // a row along the last axis at a time: which neighbours lie inside along the other axes is the same for all its elements
    let row = shape.last().copied().unwrap_or(1);
    let outer = nd.saturating_sub(1);
    let mut coords = vec![0usize; outer];
    let mut near: Vec<(isize, isize)> = Vec::with_capacity(before.len());
    for start in (0..data.len()).step_by(row.max(1)) {
        near.clear();
        near.extend(before.iter().filter_map(|(off, delta)| {
            let inside = (0..outer).all(|d| {
                let c = coords[d] as isize + off[d];
                c >= 0 && (c as usize) < shape[d]
            });
            inside.then(|| (*delta, off.last().copied().unwrap_or(0)))
        }));
        for c in 0..row {
            let flat = start + c;
            if data[flat] == 0.0 {
                continue;
            }
            for &(delta, last) in &near {
                if c.wrapping_add_signed(last) >= row {
                    continue;
                }
                let other = (flat as isize + delta) as usize;
                if data[other] != 0.0 {
                    let (a, b) = (find(&mut parent, flat), find(&mut parent, other));
                    if a != b {
                        parent[a.max(b)] = a.min(b);
                    }
                }
            }
        }
        for d in (0..outer).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    let mut labels = vec![0.0; data.len()];
    let mut next = 0usize;
    for flat in 0..data.len() {
        if data[flat] == 0.0 {
            continue;
        }
        let root = find(&mut parent, flat);
        if root == flat {
            next += 1;
            labels[flat] = next as f64;
        } else {
            labels[flat] = labels[root];
        }
    }
    Ok((NdArray::from_vec(labels, &shape)?, next))
}

fn morph(
    input: &NdArray<f64>,
    connectivity: usize,
    erode: bool,
    border_value: bool,
) -> Result<NdArray<f64>> {
    let shape = input.shape().to_vec();
    let data = input.to_vec();
    let nd = shape.len();
    if nd == 0 || data.is_empty() {
        let st = strides(&shape);
        let mut offs = offsets(nd, connectivity);
        offs.push(vec![0; nd]);
        let out: Vec<f64> = (0..data.len())
            .map(|flat| {
                let mut hit = offs.iter().map(|off| {
                    let mut at = 0usize;
                    for d in 0..nd {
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
        return NdArray::from_vec(out, &shape);
    }
    // the element itself and then each neighbour in turn, over whole rows: an erosion keeps an element only if all of them are set,
    // a dilation sets it if any is; beyond the edge a neighbour has the border value
    let st = strides(&shape);
    let mask: Vec<u8> = data.iter().map(|v| u8::from(*v != 0.0)).collect();
    let mut out = mask.clone();
    let offs = offsets(nd, connectivity);
    let last = nd - 1;
    let nl = shape[last];
    let border = u8::from(border_value);
    // combine a neighbour value into the result
    let apply = |o: &mut u8, v: u8| {
        if erode {
            *o &= v;
        } else {
            *o |= v;
        }
    };
    let mut idx = vec![0usize; last];
    for row in 0..data.len() / nl {
        let dst = &mut out[row * nl..(row + 1) * nl];
        for off in &offs {
            // the row of the neighbour, if it is inside along the other axes
            let mut base = 0usize;
            let mut inside = true;
            for d in 0..last {
                let i = idx[d] as isize + off[d];
                if i < 0 || i >= shape[d] as isize {
                    inside = false;
                    break;
                }
                base += i as usize * st[d];
            }
            if !inside {
                for o in dst.iter_mut() {
                    apply(o, border);
                }
                continue;
            }
            let sh = off[last];
            let lo = ((-sh).max(0) as usize).min(nl);
            let hi = ((nl as isize - sh).clamp(lo as isize, nl as isize)) as usize;
            for o in &mut dst[..lo] {
                apply(o, border);
            }
            for o in &mut dst[hi..] {
                apply(o, border);
            }
            if hi > lo {
                let src = &mask[(base as isize + lo as isize + sh) as usize..][..hi - lo];
                if erode {
                    for (o, v) in dst[lo..hi].iter_mut().zip(src) {
                        *o &= *v;
                    }
                } else {
                    for (o, v) in dst[lo..hi].iter_mut().zip(src) {
                        *o |= *v;
                    }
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
    NdArray::from_vec(out.iter().map(|&b| f64::from(b)).collect(), &shape)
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
    if !data.contains(&0.0) {
        return NdArray::from_vec(vec![f64::INFINITY; data.len()], &shape);
    }
    // The squared distance to the nearest zero, exactly (all the values are integers): one pass of the lower envelope of
    // parabolas along each axis in turn (Felzenszwalb and Huttenlocher), instead of every point against every zero.
    const FAR: f64 = 1e20;
    let st = strides(&shape);
    let mut g: Vec<f64> = data
        .iter()
        .map(|&v| if v == 0.0 { 0.0 } else { FAR })
        .collect();
    for (d, &n) in shape.iter().enumerate() {
        if n < 2 {
            continue;
        }
        let (mut line, mut out) = (vec![0.0; n], vec![0.0; n]);
        let (mut v, mut z) = (vec![0_usize; n], vec![0.0_f64; n + 1]);
        for base in (0..g.len()).filter(|&i| (i / st[d]).is_multiple_of(n)) {
            for (q, slot) in line.iter_mut().enumerate() {
                *slot = g[base + q * st[d]];
            }
            let mut k = 0;
            v[0] = 0;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            for q in 1..n {
                let fq = line[q] + (q * q) as f64;
                loop {
                    let p = v[k];
                    let sect = (fq - (line[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
                    if sect <= z[k] {
                        k -= 1;
                    } else {
                        k += 1;
                        v[k] = q;
                        z[k] = sect;
                        z[k + 1] = f64::INFINITY;
                        break;
                    }
                }
            }
            k = 0;
            for (q, o) in out.iter_mut().enumerate() {
                while z[k + 1] < q as f64 {
                    k += 1;
                }
                let dq = q as f64 - v[k] as f64;
                *o = dq * dq + line[v[k]];
            }
            for (q, &o) in out.iter().enumerate() {
                g[base + q * st[d]] = o;
            }
        }
    }
    NdArray::from_vec(g.into_iter().map(f64::sqrt).collect(), &shape)
}

/// Calls `visit(slot, value)` for every element whose label equals `index[slot]`, in the order of the data (`labels` integer valued; a
/// label that is not a whole number never matches). Labels up to a few times the size of the data go through a table, larger ones
/// through a hash map.
fn visit_labels(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
    mut visit: impl FnMut(usize, f64),
) -> Result<()> {
    if input.shape() != labels.shape() {
        return Err(value_error("input and labels must have the same shape"));
    }
    let (a, l) = (input.to_vec(), labels.to_vec());
    let Some(&max) = index.iter().max() else {
        return Ok(());
    };
    const NONE: usize = usize::MAX;
    if max <= 4 * a.len() + 1024 {
        // `head[label]` is the first slot that asks for the label and `next[slot]` the following one, in the order of the slots
        let mut head = vec![NONE; max + 1];
        let mut next = vec![NONE; index.len()];
        for (slot, &i) in index.iter().enumerate().rev() {
            next[slot] = head[i];
            head[i] = slot;
        }
        for (v, lv) in a.iter().zip(&l) {
            if *lv >= 0.0 && lv.fract() == 0.0 && *lv <= max as f64 {
                let mut slot = head[*lv as usize];
                while slot != NONE {
                    visit(slot, *v);
                    slot = next[slot];
                }
            }
        }
        return Ok(());
    }
    let mut slots: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for (slot, &i) in index.iter().enumerate() {
        slots.entry(i).or_default().push(slot);
    }
    for (v, lv) in a.iter().zip(&l) {
        if *lv >= 0.0
            && lv.fract() == 0.0
            && *lv < usize::MAX as f64
            && let Some(list) = slots.get(&(*lv as usize))
        {
            for &slot in list {
                visit(slot, *v);
            }
        }
    }
    Ok(())
}

/// Gathers the values of every label `1..=n` (`labels` must be integer valued).
fn groups(input: &NdArray<f64>, labels: &NdArray<f64>, index: &[usize]) -> Result<Vec<Vec<f64>>> {
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); index.len()];
    visit_labels(input, labels, index, |slot, v| out[slot].push(v))?;
    Ok(out)
}

/// The sums and the counts of the values of each label, added in the order of the data.
fn sums_and_counts(
    input: &NdArray<f64>,
    labels: &NdArray<f64>,
    index: &[usize],
) -> Result<(Vec<f64>, Vec<usize>)> {
    // the sum of an empty iterator, which is where the sum of a group starts
    let zero: f64 = std::iter::empty::<f64>().sum();
    let mut sums = vec![zero; index.len()];
    let mut counts = vec![0usize; index.len()];
    visit_labels(input, labels, index, |slot, v| {
        sums[slot] += v;
        counts[slot] += 1;
    })?;
    Ok((sums, counts))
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
    Ok(sums_and_counts(input, labels, index)?.0)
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
    let (sums, counts) = sums_and_counts(input, labels, index)?;
    Ok(sums
        .iter()
        .zip(&counts)
        .map(|(s, &c)| s / c as f64)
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
