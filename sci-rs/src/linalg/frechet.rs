//! `scipy.linalg.expm_frechet` and `expm_cond`: the Fréchet derivative of the matrix exponential and its condition number.
//!
//! The derivative is read off the exponential of the block matrix `[[A, E], [0, A]]` (SciPy's `blockEnlarge` method; its default
//! `SPS` algorithm gives the same to rounding).

use num_rs::ndarray::NdArray;

use super::decomp::svdvals;
use super::glue::{finite, square, value_error};
use super::matfuncs::expm;
use crate::Result;

/// `scipy.linalg.expm_frechet(A, E)`: the matrix exponential `expm(A)` and its Fréchet derivative at `A` in the direction `E`.
///
/// # Errors
/// `ValueError` unless `A` and `E` are square and of one shape, or have infinities or NaNs.
pub fn expm_frechet(a: &NdArray<f64>, e: &NdArray<f64>) -> Result<(NdArray<f64>, NdArray<f64>)> {
    finite(a)?;
    finite(e)?;
    let n = square(a).map_err(|_| value_error("expected A to be a square matrix"))?;
    square(e).map_err(|_| value_error("expected E to be a square matrix"))?;
    if a.shape() != e.shape() {
        return Err(value_error("expected A and E to be the same shape"));
    }
    let (ad, ed) = (a.to_vec(), e.to_vec());
    let w = 2 * n;
    let mut big = vec![0.0; w * w];
    for i in 0..n {
        for j in 0..n {
            big[i * w + j] = ad[i * n + j];
            big[i * w + n + j] = ed[i * n + j];
            big[(n + i) * w + n + j] = ad[i * n + j];
        }
    }
    let ex = expm(&NdArray::from_vec(big, &[w, w])?)?.to_vec();
    let (mut ea, mut fr) = (vec![0.0; n * n], vec![0.0; n * n]);
    for i in 0..n {
        for j in 0..n {
            ea[i * n + j] = ex[i * w + j];
            fr[i * n + j] = ex[i * w + n + j];
        }
    }
    Ok((
        NdArray::from_vec(ea, &[n, n])?,
        NdArray::from_vec(fr, &[n, n])?,
    ))
}

/// `scipy.linalg._expm_frechet.expm_frechet_kronform(A)` (the part of `expm_cond`): the `n^2` by `n^2` matrix `K` with
/// `vec(L(A, E)) = K vec(E)`, `vec` stacking columns.
///
/// # Errors
/// As [`expm_frechet`].
pub fn expm_frechet_kronform(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    finite(a)?;
    let n = square(a).map_err(|_| value_error("expected a square matrix"))?;
    let nn = n * n;
    let mut k = vec![0.0; nn * nn];
    let mut col = 0;
    for i in 0..n {
        for j in 0..n {
            let mut e = vec![0.0; nn];
            e[i * n + j] = 1.0;
            let (_, f) = expm_frechet(a, &NdArray::from_vec(e, &[n, n])?)?;
            let fd = f.to_vec();
            // vec(F) = F.T.ravel()
            for r in 0..n {
                for c in 0..n {
                    k[(c * n + r) * nn + col] = fd[r * n + c];
                }
            }
            col += 1;
        }
    }
    NdArray::from_vec(k, &[nn, nn])
}

/// `scipy.linalg.expm_cond(A)`: the relative condition number of the matrix exponential in the Frobenius norm.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn expm_cond(a: &NdArray<f64>) -> Result<f64> {
    finite(a)?;
    square(a).map_err(|_| value_error("expected a square matrix"))?;
    let x = expm(a)?;
    let k = expm_frechet_kronform(a)?;
    let fro = |m: &NdArray<f64>| m.to_vec().iter().map(|v| v * v).sum::<f64>().sqrt();
    let k_norm = svdvals(&k)?.to_vec().iter().copied().fold(0.0, f64::max);
    Ok(k_norm * fro(a) / fro(&x))
}
