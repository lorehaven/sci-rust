//! `scipy.linalg`'s Toeplitz and circulant solvers, and the principal angles between subspaces.

use num_core::Complex;
use num_rs::fft::{self as nfft, Norm};
use num_rs::ndarray::NdArray;

use super::decomp::{orth_basis, svdvals};
use super::glue::{finite, lin_alg, value_error};
use crate::Result;

/// Levinson recursion for the Toeplitz system with `a` the first column reversed (without the diagonal) followed by the first row
/// (`2n - 1` values), as SciPy's `levinson`.
fn levinson(a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    let n = b.len();
    let singular = || lin_alg("Singular principal minor");
    if a[n - 1] == 0.0 {
        return Err(singular());
    }
    let mut x = vec![0.0; n];
    let mut g = vec![0.0; n];
    let mut h = vec![0.0; n];
    x[0] = b[0] / a[n - 1];
    if n == 1 {
        return Ok(x);
    }
    g[0] = a[n - 2] / a[n - 1];
    h[0] = a[n] / a[n - 1];
    for m in 1..n {
        let mut x_num = -b[m];
        let mut x_den = -a[n - 1];
        for j in 0..m {
            let nmj = n + m - (j + 1);
            x_num += a[nmj] * x[j];
            x_den += a[nmj] * g[m - j - 1];
        }
        if x_den == 0.0 {
            return Err(singular());
        }
        x[m] = x_num / x_den;
        for j in 0..m {
            x[j] -= x[m] * g[m - j - 1];
        }
        if m == n - 1 {
            return Ok(x);
        }
        let mut g_num = -a[n - m - 2];
        let mut h_num = -a[n + m];
        let mut g_den = -a[n - 1];
        for j in 0..m {
            g_num += a[n + j - m - 1] * g[j];
            h_num += a[n + m - j - 1] * h[j];
            g_den += a[n + j - m - 1] * h[m - j - 1];
        }
        if g_den == 0.0 {
            return Err(singular());
        }
        g[m] = g_num / g_den;
        h[m] = h_num / x_den;
        let (c1, c2) = (g[m], h[m]);
        let mut k = m - 1;
        for j in 0..(m + 1) >> 1 {
            let (gj, gk, hj, hk) = (g[j], g[k], h[j], h[k]);
            g[j] = gj - c1 * hk;
            g[k] = gk - c1 * hj;
            h[j] = hj - c2 * gk;
            h[k] = hk - c2 * gj;
            k = k.wrapping_sub(1);
        }
    }
    Ok(x)
}

/// `scipy.linalg.solve_toeplitz((c, r), b)`: `x` with `T x = b`, `T` the Toeplitz matrix with first column `c` and first row `r`
/// (`r = c` conjugated, here `c` itself, if `None`), by Levinson recursion.
///
/// # Errors
/// `LinAlgError` for a singular principal minor; `ValueError` for shapes that do not fit, infinities or NaNs.
pub fn solve_toeplitz(
    c: &NdArray<f64>,
    r: Option<&NdArray<f64>>,
    b: &NdArray<f64>,
) -> Result<NdArray<f64>> {
    finite(c)?;
    finite(b)?;
    let cv = c.to_vec();
    let rv = match r {
        Some(r) => {
            finite(r)?;
            r.to_vec()
        }
        None => cv.clone(),
    };
    let n = cv.len();
    if rv.len() != n {
        return Err(value_error("incompatible dimensions"));
    }
    if b.ndim() == 0 || b.ndim() > 2 || b.shape()[0] != n {
        return Err(value_error("incompatible dimensions"));
    }
    // reversed copy of r[1:], followed by c
    let mut vals: Vec<f64> = rv[1..].iter().rev().copied().collect();
    vals.extend_from_slice(&cv);
    if b.ndim() == 1 {
        return NdArray::from_vec(levinson(&vals, &b.to_vec())?, &[n]);
    }
    let k = b.shape()[1];
    let bd = b.to_vec();
    let mut out = vec![0.0; n * k];
    for col in 0..k {
        let column: Vec<f64> = (0..n).map(|i| bd[i * k + col]).collect();
        let x = levinson(&vals, &column)?;
        for (i, v) in x.into_iter().enumerate() {
            out[i * k + col] = v;
        }
    }
    NdArray::from_vec(out, &[n, k])
}

/// `scipy.linalg.solve_circulant(c, b, singular, tol)`: `x` with `C x = b`, `C` the circulant matrix with first column `c`, by
/// division in Fourier space. `raise` selects what happens at a (near) zero of `fft(c)`: an error, or the component left out.
///
/// # Errors
/// `LinAlgError` for a near singular matrix when `raise_singular`; `ValueError` for lengths that differ.
pub fn solve_circulant(
    c: &NdArray<f64>,
    b: &NdArray<f64>,
    raise_singular: bool,
    tol: Option<f64>,
) -> Result<NdArray<f64>> {
    finite(c)?;
    finite(b)?;
    if c.ndim() > 1 || b.ndim() != 1 || c.size() != b.size() {
        return Err(value_error(format!(
            "Shapes of c {:?} and b {:?} are incompatible",
            c.shape(),
            b.shape()
        )));
    }
    let n = c.size();
    if n == 0 {
        return Ok(b.copy());
    }
    let fft = |a: &NdArray<f64>| {
        nfft::fft(a, None, -1, Norm::Backward).map_err(|e| lin_alg(e.message().to_string()))
    };
    let fc = fft(c)?.to_vec();
    let fb = fft(b)?.to_vec();
    let abs: Vec<f64> = fc.iter().map(|z| z.norm()).collect();
    let tol =
        tol.unwrap_or_else(|| abs.iter().copied().fold(0.0, f64::max) * n as f64 * f64::EPSILON);
    let near_zero: Vec<bool> = abs.iter().map(|&v| v <= tol).collect();
    if near_zero.iter().any(|&z| z) && raise_singular {
        return Err(lin_alg("near singular circulant matrix."));
    }
    let q: Vec<Complex<f64>> = fb
        .iter()
        .zip(&fc)
        .zip(&near_zero)
        .map(|((&b, &c), &z)| if z { Complex::new(0.0, 0.0) } else { b / c })
        .collect();
    let x = nfft::ifft(&NdArray::from_vec(q, &[n])?, None, -1, Norm::Backward)
        .map_err(|e| lin_alg(e.message().to_string()))?;
    NdArray::from_vec(x.to_vec().iter().map(|z| z.re).collect(), &[n])
}

/// `scipy.linalg.subspace_angles(A, B)`: the principal angles between the column spaces of `A` and `B`, largest first.
///
/// # Errors
/// `ValueError` unless both are matrices with the same number of rows, or have infinities or NaNs.
pub fn subspace_angles(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<NdArray<f64>> {
    if a.ndim() != 2 {
        return Err(value_error(format!(
            "expected 2D array, got shape {:?}",
            a.shape()
        )));
    }
    let qa = orth_basis(a)?;
    if b.ndim() != 2 {
        return Err(value_error(format!(
            "expected 2D array, got shape {:?}",
            b.shape()
        )));
    }
    if b.shape()[0] != qa.shape()[0] {
        return Err(value_error(format!(
            "A and B must have the same number of rows, got {} and {}",
            qa.shape()[0],
            b.shape()[0]
        )));
    }
    let qb = orth_basis(b)?;
    let (m, ka, kb) = (qa.shape()[0], qa.shape()[1], qb.shape()[1]);
    let (qad, qbd) = (qa.to_vec(), qb.to_vec());
    // QA^T QB
    let mut c = vec![0.0; ka * kb];
    for i in 0..ka {
        for j in 0..kb {
            c[i * kb + j] = (0..m).map(|q| qad[q * ka + i] * qbd[q * kb + j]).sum();
        }
    }
    let cmat = NdArray::from_vec(c.clone(), &[ka, kb])?;
    let sigma = svdvals(&cmat)?.to_vec();
    // B = QB - QA (QA^T QB)   or   QA - QB (QA^T QB)^T
    let resid = if ka >= kb {
        let mut r = vec![0.0; m * kb];
        for i in 0..m {
            for j in 0..kb {
                let proj: f64 = (0..ka).map(|q| qad[i * ka + q] * c[q * kb + j]).sum();
                r[i * kb + j] = qbd[i * kb + j] - proj;
            }
        }
        NdArray::from_vec(r, &[m, kb])?
    } else {
        let mut r = vec![0.0; m * ka];
        for i in 0..m {
            for j in 0..ka {
                let proj: f64 = (0..kb).map(|q| qbd[i * kb + q] * c[j * kb + q]).sum();
                r[i * ka + j] = qad[i * ka + j] - proj;
            }
        }
        NdArray::from_vec(r, &[m, ka])?
    };
    let mask: Vec<bool> = sigma.iter().map(|s| s * s >= 0.5).collect();
    let mu_arcsin: Vec<f64> = if mask.iter().any(|&b| b) {
        svdvals(&resid)?
            .to_vec()
            .iter()
            .map(|v| v.clamp(-1.0, 1.0).asin())
            .collect()
    } else {
        vec![0.0]
    };
    let k = sigma.len();
    let theta: Vec<f64> = (0..k)
        .map(|i| {
            if mask[i] {
                mu_arcsin.get(i).copied().unwrap_or(0.0)
            } else {
                sigma[k - 1 - i].clamp(-1.0, 1.0).acos()
            }
        })
        .collect();
    NdArray::from_vec(theta, &[k])
}
