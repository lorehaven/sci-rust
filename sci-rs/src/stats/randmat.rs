//! Random matrices and directions of `scipy.stats`: `ortho_group`, `special_ortho_group`, `unitary_group`, `uniform_direction`
//! and `random_correlation`, drawing from a NumPy-compatible [`Generator`] in the order SciPy does.

#![allow(clippy::needless_range_loop)]

use num_core::Complex;
use num_rs::random::{BitGenerator, Generator};

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A real square matrix, row by row.
pub type RealMatrix = Vec<Vec<f64>>;
/// A complex square matrix, row by row.
pub type ComplexMatrix = Vec<Vec<Complex<f64>>>;

/// `Q` of the QR decomposition scaled so that `R` has a positive real diagonal: the same matrix whichever algorithm made it.
fn unique_q(a: &[Vec<Complex<f64>>]) -> Vec<Vec<Complex<f64>>> {
    let n = a.len();
    let mut cols: Vec<Vec<Complex<f64>>> =
        (0..n).map(|j| (0..n).map(|i| a[i][j]).collect()).collect();
    for j in 0..n {
        // Gram-Schmidt twice against the earlier columns, for orthogonality to rounding
        for _ in 0..2 {
            for k in 0..j {
                let dot: Complex<f64> = (0..n).map(|i| cols[k][i].conj() * cols[j][i]).sum();
                for i in 0..n {
                    let v = cols[k][i] * dot;
                    cols[j][i] -= v;
                }
            }
        }
        let norm = cols[j].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        for z in &mut cols[j] {
            *z = Complex::new(z.re / norm, z.im / norm);
        }
    }
    (0..n)
        .map(|i| (0..n).map(|j| cols[j][i]).collect())
        .collect()
}

fn normals<B: BitGenerator>(rng: &mut Generator<B>, count: usize) -> Vec<f64> {
    rng.standard_normal(&[count]).to_vec()
}

fn check_dim(dim: usize) -> Result<()> {
    if dim == 0 {
        return Err(value_error(
            "Dimension of rotation must be specified, and must be a scalar positive integer.",
        ));
    }
    Ok(())
}

/// `scipy.stats.ortho_group.rvs(dim, size, random_state)`: `size` Haar-distributed orthogonal matrices.
///
/// # Errors
/// `ValueError` for `dim == 0`.
pub fn ortho_group_rvs<B: BitGenerator>(
    dim: usize,
    size: usize,
    rng: &mut Generator<B>,
) -> Result<Vec<RealMatrix>> {
    check_dim(dim)?;
    let z = normals(rng, size.max(1) * dim * dim);
    Ok(z.chunks(dim * dim)
        .map(|m| {
            let a: Vec<Vec<Complex<f64>>> = (0..dim)
                .map(|i| {
                    (0..dim)
                        .map(|j| Complex::new(m[i * dim + j], 0.0))
                        .collect()
                })
                .collect();
            unique_q(&a)
                .iter()
                .map(|r| r.iter().map(|c| c.re).collect())
                .collect()
        })
        .collect())
}

/// `scipy.stats.special_ortho_group.rvs(dim, size, random_state)`: Haar-distributed rotation matrices (determinant 1).
///
/// # Errors
/// `ValueError` for `dim == 0`.
pub fn special_ortho_group_rvs<B: BitGenerator>(
    dim: usize,
    size: usize,
    rng: &mut Generator<B>,
) -> Result<Vec<RealMatrix>> {
    let mut qs = ortho_group_rvs(dim, size, rng)?;
    for q in &mut qs {
        let flat: Vec<f64> = q.iter().flatten().copied().collect();
        let det = num_rs::ndarray::NdArray::from_vec(flat, &[dim, dim])
            .and_then(|a| crate::linalg::det(&a))?;
        for v in &mut q[0] {
            *v /= det;
        }
    }
    Ok(qs)
}

/// `scipy.stats.unitary_group.rvs(dim, size, random_state)`: Haar-distributed unitary matrices.
///
/// # Errors
/// `ValueError` for `dim == 0`.
pub fn unitary_group_rvs<B: BitGenerator>(
    dim: usize,
    size: usize,
    rng: &mut Generator<B>,
) -> Result<Vec<ComplexMatrix>> {
    check_dim(dim)?;
    let n = size.max(1) * dim * dim;
    let re = normals(rng, n);
    let im = normals(rng, n);
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut out = Vec::new();
    for m in 0..size.max(1) {
        let base = m * dim * dim;
        let a: ComplexMatrix = (0..dim)
            .map(|i| {
                (0..dim)
                    .map(|j| Complex::new(s * re[base + i * dim + j], s * im[base + i * dim + j]))
                    .collect()
            })
            .collect();
        out.push(unique_q(&a));
    }
    Ok(out)
}

/// `scipy.stats.uniform_direction.rvs(dim, size, random_state)`: `size` unit vectors uniform on the sphere.
///
/// # Errors
/// `ValueError` for `dim == 0`.
pub fn uniform_direction_rvs<B: BitGenerator>(
    dim: usize,
    size: usize,
    rng: &mut Generator<B>,
) -> Result<Vec<Vec<f64>>> {
    check_dim(dim)?;
    let z = normals(rng, size * dim);
    Ok(z.chunks(dim)
        .map(|v| {
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter().map(|x| x / norm).collect()
        })
        .collect())
}

fn givens_to_1(aii: f64, ajj: f64, aij: f64) -> (f64, f64) {
    let aiid = aii - 1.0;
    let ajjd = ajj - 1.0;
    if ajjd == 0.0 {
        return (0.0, 1.0);
    }
    let dd = (aij * aij - aiid * ajjd).max(0.0).sqrt();
    let t = (aij + dd.copysign(aij)) / ajjd;
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = if c == 0.0 { 1.0 } else { c * t };
    (c, s)
}

/// `scipy.stats.random_correlation.rvs(eigs, random_state, tol, diag_tol)`: a random correlation matrix with the given
/// eigenvalues.
///
/// # Errors
/// `ValueError` for fewer than two eigenvalues, a sum other than the dimension or a negative eigenvalue; `RuntimeError`-style
/// `ValueError` if the result does not have a unit diagonal.
pub fn random_correlation_rvs<B: BitGenerator>(
    eigs: &[f64],
    rng: &mut Generator<B>,
    tol: f64,
    diag_tol: f64,
) -> Result<RealMatrix> {
    let d = eigs.len();
    if d <= 1 {
        return Err(value_error(
            "Array 'eigs' must be a vector of length greater than 1.",
        ));
    }
    if (eigs.iter().sum::<f64>() - d as f64).abs() > tol {
        return Err(value_error("Sum of eigenvalues must equal dimensionality."));
    }
    if eigs.iter().any(|&x| x < -tol) {
        return Err(value_error("All eigenvalues must be non-negative."));
    }
    let q = ortho_group_rvs(d, 1, rng)?.remove(0);
    // m = q diag(eigs) q^T
    let mut m = vec![vec![0.0; d]; d];
    for i in 0..d {
        for j in 0..d {
            m[i][j] = (0..d).map(|k| q[i][k] * eigs[k] * q[j][k]).sum();
        }
    }
    for i in 0..d - 1 {
        if m[i][i] == 1.0 {
            continue;
        }
        let want_below = m[i][i] > 1.0;
        let mut j = i + 1;
        while j < d - 1 {
            let found = if want_below {
                m[j][j] < 1.0
            } else {
                m[j][j] > 1.0
            };
            if found {
                break;
            }
            j += 1;
        }
        let (c, s) = givens_to_1(m[i][i], m[j][j], m[i][j]);
        // drot(x = row i, y = row j, c, -s): x' = c x - s y, y' = c y + s x
        for k in 0..d {
            let (x, y) = (m[i][k], m[j][k]);
            m[i][k] = c * x - s * y;
            m[j][k] = c * y + s * x;
        }
        for row in &mut m {
            let (x, y) = (row[i], row[j]);
            row[i] = c * x - s * y;
            row[j] = c * y + s * x;
        }
    }
    if (0..d).any(|i| (m[i][i] - 1.0).abs() > diag_tol) {
        return Err(value_error("Failed to generate a valid correlation matrix"));
    }
    Ok(m)
}
