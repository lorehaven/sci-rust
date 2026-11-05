//! `procrustes`, `directed_hausdorff` and `geometric_slerp` of `scipy.spatial`.

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The Procrustes analysis of two matrices: both standardised, the second rotated onto the first, and the sum of squared
/// differences.
#[derive(Clone, Debug, PartialEq)]
pub struct Procrustes {
    /// The first matrix, centred and scaled to unit norm.
    pub mtx1: Vec<Vec<f64>>,
    /// The second matrix, standardised and transformed to fit the first.
    pub mtx2: Vec<Vec<f64>>,
    /// The sum of squared differences between the two.
    pub disparity: f64,
}

fn standardise(m: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let (n, k) = (m.len(), m[0].len());
    let means: Vec<f64> = (0..k)
        .map(|j| m.iter().map(|r| r[j]).sum::<f64>() / n as f64)
        .collect();
    let mut c: Vec<Vec<f64>> = m
        .iter()
        .map(|r| r.iter().zip(&means).map(|(v, mu)| v - mu).collect())
        .collect();
    let norm = c.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    if norm == 0.0 {
        return Err(value_error("Input matrices must contain >1 unique points"));
    }
    for r in &mut c {
        for v in r {
            *v /= norm;
        }
    }
    Ok(c)
}

/// `scipy.spatial.procrustes(data1, data2)`.
///
/// # Errors
/// `ValueError` for empty or mismatched matrices, or a matrix whose points are all equal.
pub fn procrustes(data1: &[Vec<f64>], data2: &[Vec<f64>]) -> Result<Procrustes> {
    if data1.is_empty()
        || data1[0].is_empty()
        || data1.len() != data2.len()
        || data1[0].len() != data2[0].len()
    {
        return Err(value_error(
            "Input matrices must be of same shape and non-empty",
        ));
    }
    let (m1, m2) = (standardise(data1)?, standardise(data2)?);
    let (n, k) = (m1.len(), m1[0].len());
    let flat = |m: &[Vec<f64>]| NdArray::from_vec(m.iter().flatten().copied().collect(), &[n, k]);
    let (r, s) = crate::linalg::orthogonal_procrustes(&flat(&m1)?, &flat(&m2)?)?;
    let rv = r.to_vec();
    // mtx2 @ R.T * s
    let mtx2: Vec<Vec<f64>> = m2
        .iter()
        .map(|row| {
            (0..k)
                .map(|j| (0..k).map(|l| row[l] * rv[j * k + l]).sum::<f64>() * s)
                .collect()
        })
        .collect();
    let disparity = m1
        .iter()
        .zip(&mtx2)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>())
        .sum();
    Ok(Procrustes {
        mtx1: m1,
        mtx2,
        disparity,
    })
}

/// `scipy.spatial.distance.directed_hausdorff(u, v)`: the directed Hausdorff distance from `u` to `v` and the indices of the pair
/// that attains it.
///
/// # Errors
/// `ValueError` for empty sets or points of different dimension.
pub fn directed_hausdorff(u: &[Vec<f64>], v: &[Vec<f64>]) -> Result<(f64, usize, usize)> {
    if u.is_empty() || v.is_empty() || u[0].len() != v[0].len() {
        return Err(value_error(
            "u and v need to have the same number of columns",
        ));
    }
    let dist2 = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    let (mut best, mut iu, mut iv) = (0.0, 0, 0);
    for (i, a) in u.iter().enumerate() {
        let (mut nearest, mut j_near) = (f64::INFINITY, 0);
        for (j, b) in v.iter().enumerate() {
            let d = dist2(a, b);
            if d < nearest {
                nearest = d;
                j_near = j;
            }
        }
        if nearest > best {
            best = nearest;
            iu = i;
            iv = j_near;
        }
    }
    Ok((best.sqrt(), iu, iv))
}

/// `scipy.spatial.geometric_slerp(start, end, t)`: points along the great-circle arc between two points of the unit sphere.
///
/// # Errors
/// `ValueError` for points off the unit sphere, of different or too small a dimension, or antipodal.
pub fn geometric_slerp(start: &[f64], end: &[f64], t: &[f64]) -> Result<Vec<Vec<f64>>> {
    if start.len() != end.len() {
        return Err(value_error(
            "The dimensions of start and end must match (have same size)",
        ));
    }
    if start.len() < 2 {
        return Err(value_error(
            "The start and end coordinates must both be in at least two-dimensional space",
        ));
    }
    if start == end {
        return Ok(vec![start.to_vec(); t.len()]);
    }
    for p in [start, end] {
        let n = p.iter().map(|v| v * v).sum::<f64>().sqrt();
        if (n - 1.0).abs() > 1e-9 {
            return Err(value_error("start and end are not on a unit n-sphere"));
        }
    }
    let dot: f64 = start.iter().zip(end).map(|(a, b)| a * b).sum();
    let omega = dot.clamp(-1.0, 1.0).acos();
    if (std::f64::consts::PI - omega).abs() < 1e-8 {
        return Err(value_error(
            "start and end are antipodes; the slerp path is ambiguous",
        ));
    }
    let so = omega.sin();
    Ok(t.iter()
        .map(|&tv| {
            if omega.abs() < 1e-8 {
                start
                    .iter()
                    .zip(end)
                    .map(|(a, b)| a * (1.0 - tv) + b * tv)
                    .collect()
            } else {
                let (s1, s2) = (((1.0 - tv) * omega).sin() / so, (tv * omega).sin() / so);
                start
                    .iter()
                    .zip(end)
                    .map(|(a, b)| s1 * a + s2 * b)
                    .collect()
            }
        })
        .collect())
}
