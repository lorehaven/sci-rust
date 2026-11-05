//! `scipy.stats.qmc`: the unscrambled Halton sequence, `scale`, and the discrepancy measures `CD`, `WD`, `MD` and `L2-star`.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

const PRIMES: [u64; 25] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];

/// `qmc.Halton(d, scramble=False).random(n)` after skipping `start` points: `n` points of the Halton sequence in `d` dimensions.
///
/// # Errors
/// `ValueError` for `d` outside 1 to 25.
pub fn halton(d: usize, n: usize, start: usize) -> Result<Vec<Vec<f64>>> {
    if d == 0 || d > PRIMES.len() {
        return Err(value_error("d must be between 1 and 25"));
    }
    Ok((start..start + n)
        .map(|i| {
            PRIMES[..d]
                .iter()
                .map(|&p| {
                    let (mut f, mut r, mut k) = (1.0, 0.0, i as u64);
                    while k > 0 {
                        f /= p as f64;
                        r += f * (k % p) as f64;
                        k /= p;
                    }
                    r
                })
                .collect()
        })
        .collect())
}

/// `qmc.scale(sample, l_bounds, u_bounds, reverse)`: maps the unit hypercube to the bounds (or back with `reverse`).
///
/// # Errors
/// `ValueError` if the bounds do not fit the dimension or are not ordered.
pub fn scale(
    sample: &[Vec<f64>],
    lower: &[f64],
    upper: &[f64],
    reverse: bool,
) -> Result<Vec<Vec<f64>>> {
    if lower.len() != upper.len() || sample.iter().any(|r| r.len() != lower.len()) {
        return Err(value_error(
            "Bounds do not match the dimension of the sample",
        ));
    }
    if lower.iter().zip(upper).any(|(l, u)| l > u) {
        return Err(value_error("Bounds are not consistent a < b"));
    }
    Ok(sample
        .iter()
        .map(|r| {
            r.iter()
                .zip(lower.iter().zip(upper))
                .map(|(&x, (&l, &u))| {
                    if reverse {
                        (x - l) / (u - l)
                    } else {
                        l + x * (u - l)
                    }
                })
                .collect()
        })
        .collect())
}

/// The measure of [`discrepancy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Discrepancy {
    /// Centered.
    Cd,
    /// Wrap-around.
    Wd,
    /// Mixture.
    Md,
    /// L2-star.
    L2Star,
}

/// `qmc.discrepancy(sample, method)` for a sample in the unit hypercube.
///
/// # Errors
/// `ValueError` for an empty sample, ragged rows, or points outside `[0, 1]`.
pub fn discrepancy(sample: &[Vec<f64>], method: Discrepancy) -> Result<f64> {
    let n = sample.len();
    let d = sample.first().map_or(0, Vec::len);
    if n == 0 || d == 0 || sample.iter().any(|r| r.len() != d) {
        return Err(value_error("sample is empty or ragged"));
    }
    if sample.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(value_error("Sample is not in unit hypercube"));
    }
    let (nf, df) = (n as f64, d as i32);
    let single = |f: &dyn Fn(f64) -> f64| -> f64 {
        sample
            .iter()
            .map(|r| r.iter().map(|&x| f(x)).product::<f64>())
            .sum()
    };
    let double = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
        let mut total = 0.0;
        for a in sample {
            for b in sample {
                total += a.iter().zip(b).map(|(&x, &y)| f(x, y)).product::<f64>();
            }
        }
        total
    };
    Ok(match method {
        Discrepancy::Cd => {
            (13.0f64 / 12.0).powi(df)
                - 2.0 / nf * single(&|x| 1.0 + 0.5 * (x - 0.5).abs() - 0.5 * (x - 0.5).powi(2))
                + double(&|x, y| {
                    1.0 + 0.5 * (x - 0.5).abs() + 0.5 * (y - 0.5).abs() - 0.5 * (x - y).abs()
                }) / (nf * nf)
        }
        Discrepancy::Wd => {
            -(4.0f64 / 3.0).powi(df)
                + double(&|x, y| 1.5 - (x - y).abs() + (x - y).powi(2)) / (nf * nf)
        }
        Discrepancy::Md => {
            (19.0f64 / 12.0).powi(df)
                - 2.0 / nf
                    * single(&|x| 5.0 / 3.0 - 0.25 * (x - 0.5).abs() - 0.25 * (x - 0.5).powi(2))
                + double(&|x, y| {
                    15.0 / 8.0
                        - 0.25 * (x - 0.5).abs()
                        - 0.25 * (y - 0.5).abs()
                        - 0.75 * (x - y).abs()
                        + 0.5 * (x - y).powi(2)
                }) / (nf * nf)
        }
        Discrepancy::L2Star => ((1.0f64 / 3.0).powi(df)
            - 2.0f64.powi(1 - df) / nf * single(&|x| 1.0 - x * x)
            + double(&|x, y| 1.0 - x.max(y)) / (nf * nf))
            .sqrt(),
    })
}

/// The method of [`geometric_discrepancy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometricMethod {
    /// The smallest distance between two distinct points.
    MinDist,
    /// The mean edge length of the minimum spanning tree.
    Mst,
}

/// `qmc.geometric_discrepancy(sample, method, metric)`: the geometric quality of a sample in the unit hypercube.
///
/// # Errors
/// `ValueError` for fewer than two points or points outside the unit hypercube.
pub fn geometric_discrepancy(
    sample: &[Vec<f64>],
    method: GeometricMethod,
    metric: &crate::spatial::Metric,
) -> Result<f64> {
    if sample.len() < 2 {
        return Err(value_error("Sample must contain at least two points"));
    }
    if sample.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(value_error("Sample is not in unit hypercube"));
    }
    let dists = crate::spatial::pdist(sample, metric)?;
    match method {
        GeometricMethod::MinDist => Ok(dists
            .iter()
            .copied()
            .filter(|d| *d != 0.0)
            .fold(f64::INFINITY, f64::min)),
        GeometricMethod::Mst => {
            let square = crate::spatial::squareform(&dists)?;
            let g = crate::sparse::CsrMatrix::from_dense(&square);
            let tree = crate::sparse::csgraph::minimum_spanning_tree(&g)?;
            let edges: Vec<f64> = tree.iter().map(|e| e.2).filter(|w| *w != 0.0).collect();
            Ok(edges.iter().sum::<f64>() / edges.len() as f64)
        }
    }
}

/// `scipy.stats.qmc.update_discrepancy(x_new, sample, initial_disc)`: SciPy's incremental update of the centered discrepancy when
/// the point `x_new` is added to `sample`: `initial_disc` plus the terms `-2 t1 / (n + 1) + (2 sum t2 + t3) / (n + 1)^2` (the
/// formula as SciPy implements it, which is not the full centered discrepancy of the enlarged sample).
///
/// # Errors
/// `ValueError` if `sample` is not a rectangular array in the unit hypercube, `x_new` is not in it, or their dimensions differ.
pub fn update_discrepancy(x_new: &[f64], sample: &[Vec<f64>], initial_disc: f64) -> Result<f64> {
    let d = x_new.len();
    if sample.is_empty() || sample.iter().any(|r| r.len() != d) {
        return Err(NumError::new(
            ErrorKind::Value,
            "x_new and sample must be broadcastable".to_string(),
        ));
    }
    if sample.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(NumError::new(
            ErrorKind::Value,
            "Sample is not in unit hypercube".to_string(),
        ));
    }
    if x_new.iter().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(NumError::new(
            ErrorKind::Value,
            "x_new is not in unit hypercube".to_string(),
        ));
    }
    let n = sample.len() as f64;
    let ab = |v: f64| (v - 0.5).abs();
    let t1: f64 = x_new
        .iter()
        .map(|&x| 1.0 + 0.5 * ab(x) - 0.5 * ab(x) * ab(x))
        .product();
    let t2: f64 = sample
        .iter()
        .map(|s| {
            x_new
                .iter()
                .zip(s)
                .map(|(&x, &sj)| 1.0 + 0.5 * ab(x) + 0.5 * ab(sj) - 0.5 * (x - sj).abs())
                .product::<f64>()
        })
        .sum();
    let t3: f64 = x_new.iter().map(|&x| 1.0 + ab(x)).product();
    Ok(initial_disc - 2.0 * t1 / (n + 1.0) + (2.0 * t2 + t3) / ((n + 1.0) * (n + 1.0)))
}
