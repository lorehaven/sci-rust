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

/// `scipy.spatial.minkowski_distance_p(x, y, p)`: the `p`-th power of the Minkowski distance between corresponding rows (`inf` gives
/// the maximum, `1` the sum of absolute differences).
///
/// # Errors
/// `ValueError` for rows of different sizes or lengths.
pub fn minkowski_distance_p(x: &[Vec<f64>], y: &[Vec<f64>], p: f64) -> Result<Vec<f64>> {
    if x.len() != y.len() || x.iter().zip(y).any(|(a, b)| a.len() != b.len()) {
        return Err(value_error("x and y must have the same shape"));
    }
    Ok(x.iter()
        .zip(y)
        .map(|(a, b)| {
            let diffs = a.iter().zip(b).map(|(u, v)| (u - v).abs());
            if p.is_infinite() {
                diffs.fold(0.0, f64::max)
            } else if p == 1.0 {
                diffs.sum()
            } else {
                diffs.map(|d| d.powf(p)).sum()
            }
        })
        .collect())
}

/// `scipy.spatial.minkowski_distance(x, y, p)`: the Minkowski distance between corresponding rows.
///
/// # Errors
/// As [`minkowski_distance_p`].
pub fn minkowski_distance(x: &[Vec<f64>], y: &[Vec<f64>], p: f64) -> Result<Vec<f64>> {
    let d = minkowski_distance_p(x, y, p)?;
    Ok(if p.is_infinite() || p == 1.0 {
        d
    } else {
        d.into_iter().map(|v| v.powf(1.0 / p)).collect()
    })
}

/// `scipy.spatial.Rectangle(maxes, mins)`: a hyperrectangle.
#[derive(Clone, Debug, PartialEq)]
pub struct Rectangle {
    /// The upper bounds.
    pub maxes: Vec<f64>,
    /// The lower bounds.
    pub mins: Vec<f64>,
}

impl Rectangle {
    /// A rectangle with the larger of each pair of bounds as the upper one.
    ///
    /// # Errors
    /// `ValueError` for bounds of different lengths.
    pub fn new(maxes: &[f64], mins: &[f64]) -> Result<Self> {
        if maxes.len() != mins.len() {
            return Err(value_error("maxes and mins must have the same length"));
        }
        Ok(Self {
            maxes: maxes.iter().zip(mins).map(|(a, b)| a.max(*b)).collect(),
            mins: maxes.iter().zip(mins).map(|(a, b)| a.min(*b)).collect(),
        })
    }

    /// The volume.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.maxes
            .iter()
            .zip(&self.mins)
            .map(|(a, b)| a - b)
            .product()
    }

    /// The two rectangles from cutting at `split` along dimension `d`.
    #[must_use]
    pub fn split(&self, d: usize, split: f64) -> (Rectangle, Rectangle) {
        let mut less_max = self.maxes.clone();
        less_max[d] = split;
        let mut greater_min = self.mins.clone();
        greater_min[d] = split;
        (
            Rectangle {
                maxes: less_max,
                mins: self.mins.clone(),
            },
            Rectangle {
                maxes: self.maxes.clone(),
                mins: greater_min,
            },
        )
    }

    fn norm(parts: impl Iterator<Item = f64>, p: f64) -> f64 {
        if p.is_infinite() {
            parts.fold(0.0, f64::max)
        } else if p == 1.0 {
            parts.sum()
        } else {
            parts.map(|v| v.powf(p)).sum::<f64>().powf(1.0 / p)
        }
    }

    /// The smallest Minkowski distance from `x` to a point of the rectangle.
    #[must_use]
    pub fn min_distance_point(&self, x: &[f64], p: f64) -> f64 {
        Self::norm(
            x.iter()
                .zip(self.mins.iter().zip(&self.maxes))
                .map(|(xi, (lo, hi))| (lo - xi).max(xi - hi).max(0.0)),
            p,
        )
    }

    /// The largest Minkowski distance from `x` to a point of the rectangle.
    #[must_use]
    pub fn max_distance_point(&self, x: &[f64], p: f64) -> f64 {
        Self::norm(
            x.iter()
                .zip(self.mins.iter().zip(&self.maxes))
                .map(|(xi, (lo, hi))| (hi - xi).max(xi - lo)),
            p,
        )
    }

    /// The smallest Minkowski distance between a point of this rectangle and one of `other`.
    #[must_use]
    pub fn min_distance_rectangle(&self, other: &Rectangle, p: f64) -> f64 {
        Self::norm(
            (0..self.maxes.len()).map(|i| {
                (self.mins[i] - other.maxes[i])
                    .max(other.mins[i] - self.maxes[i])
                    .max(0.0)
            }),
            p,
        )
    }

    /// The largest Minkowski distance between a point of this rectangle and one of `other`.
    #[must_use]
    pub fn max_distance_rectangle(&self, other: &Rectangle, p: f64) -> f64 {
        Self::norm(
            (0..self.maxes.len())
                .map(|i| (self.maxes[i] - other.mins[i]).max(other.maxes[i] - self.mins[i])),
            p,
        )
    }
}

/// `scipy.spatial.distance.is_valid_dm(D, tol)`: whether `d` is a valid square distance matrix (symmetric, with a zero diagonal,
/// both to within `tol`).
#[must_use]
pub fn is_valid_dm(d: &[Vec<f64>], tol: f64) -> bool {
    let n = d.len();
    if d.iter().any(|r| r.len() != n) {
        return false;
    }
    if tol == 0.0 {
        (0..n).all(|i| d[i][i] == 0.0 && (0..n).all(|j| d[i][j] == d[j][i]))
    } else {
        let asym = (0..n)
            .map(|i| (0..n).map(|j| (d[i][j] - d[j][i]).abs()).sum::<f64>())
            .fold(0.0, f64::max);
        let diag = (0..n).map(|i| d[i][i].abs()).fold(0.0, f64::max);
        asym <= tol && diag <= tol
    }
}

/// `scipy.spatial.distance.is_valid_y(y)`: whether `y` is a valid condensed distance matrix (its length is `n (n - 1) / 2`).
#[must_use]
pub fn is_valid_y(y: &[f64]) -> bool {
    let n = y.len();
    let d = ((n * 2) as f64).sqrt().ceil() as usize;
    d * d.saturating_sub(1) / 2 == n
}

/// `scipy.spatial.distance.num_obs_dm(d)`: the number of observations of a square distance matrix.
///
/// # Errors
/// `ValueError` for a matrix that is not square.
pub fn num_obs_dm(d: &[Vec<f64>]) -> Result<usize> {
    if d.iter().any(|r| r.len() != d.len()) {
        return Err(value_error("The distance matrix must be square."));
    }
    Ok(d.len())
}

/// `scipy.spatial.distance.num_obs_y(Y)`: the number of observations of a condensed distance matrix.
///
/// # Errors
/// `ValueError` for an empty `y` or a length that is not `n (n - 1) / 2`.
pub fn num_obs_y(y: &[f64]) -> Result<usize> {
    let k = y.len();
    if k == 0 {
        return Err(value_error(
            "The number of observations cannot be determined on an empty distance matrix.",
        ));
    }
    let d = ((k * 2) as f64).sqrt().ceil() as usize;
    if d * (d - 1) / 2 != k {
        return Err(value_error(
            "Invalid condensed distance matrix passed. Must be some k where k=(n choose 2) for some n >= 2.",
        ));
    }
    Ok(d)
}

/// `scipy.spatial.HalfspaceIntersection(halfspaces, interior_point)`: the vertices of the intersection of the half-spaces
/// `A x + b <= 0` (a row of `halfspaces` is `[A | b]`). SciPy finds them from the convex hull of the dual points; the port solves
/// every `d` of the bounding hyperplanes and keeps the feasible solutions, so the vertices come out in a different order.
#[derive(Clone, Debug, PartialEq)]
pub struct HalfspaceIntersection {
    /// The vertices of the intersection.
    pub intersections: Vec<Vec<f64>>,
    /// The interior point.
    pub interior_point: Vec<f64>,
}

impl HalfspaceIntersection {
    /// The intersection of the half-spaces.
    ///
    /// # Errors
    /// `ValueError` for ragged input, an interior point that is not strictly inside, or an unbounded intersection.
    pub fn new(halfspaces: &[Vec<f64>], interior_point: &[f64]) -> Result<Self> {
        let d = interior_point.len();
        let m = halfspaces.len();
        if d == 0 || m <= d || halfspaces.iter().any(|h| h.len() != d + 1) {
            return Err(value_error("halfspaces must be (m, d + 1) with m > d"));
        }
        for h in halfspaces {
            let v: f64 = h[..d]
                .iter()
                .zip(interior_point)
                .map(|(a, x)| a * x)
                .sum::<f64>()
                + h[d];
            if v >= 0.0 {
                return Err(value_error(
                    "Interior point is not strictly inside the half-spaces",
                ));
            }
        }
        let feasible = |x: &[f64]| {
            halfspaces.iter().all(|h| {
                let v: f64 = h[..d].iter().zip(x).map(|(a, xi)| a * xi).sum::<f64>() + h[d];
                v <= 1e-9 * (1.0 + h[..d].iter().map(|a| a.abs()).sum::<f64>())
            })
        };
        let mut found: Vec<Vec<f64>> = Vec::new();
        let mut pick: Vec<usize> = (0..d).collect();
        loop {
            // solve A_pick x = -b_pick
            let a: Vec<f64> = pick
                .iter()
                .flat_map(|&i| halfspaces[i][..d].to_vec())
                .collect();
            let rhs: Vec<f64> = pick.iter().map(|&i| -halfspaces[i][d]).collect();
            if let Ok(x) = NdArray::from_vec(a, &[d, d]).and_then(|am| {
                crate::linalg::solve(
                    &am,
                    &NdArray::from_values(rhs),
                    crate::linalg::AssumeA::General,
                    false,
                    false,
                )
            }) {
                let x = x.to_vec();
                if x.iter().all(|v| v.is_finite())
                    && feasible(&x)
                    && !found
                        .iter()
                        .any(|f| f.iter().zip(&x).all(|(p, q)| (p - q).abs() < 1e-9))
                {
                    found.push(x);
                }
            }
            // the next combination of d out of m
            let mut i = d;
            loop {
                if i == 0 {
                    return if found.is_empty() {
                        Err(value_error("the intersection is empty or unbounded"))
                    } else {
                        Ok(Self {
                            intersections: found,
                            interior_point: interior_point.to_vec(),
                        })
                    };
                }
                i -= 1;
                if pick[i] != i + m - d {
                    break;
                }
            }
            pick[i] += 1;
            for j in i + 1..d {
                pick[j] = pick[j - 1] + 1;
            }
        }
    }
}
