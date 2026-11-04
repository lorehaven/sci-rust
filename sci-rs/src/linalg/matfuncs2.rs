//! `scipy.linalg.sqrtm`, `funm` and `signm`: matrix functions by the Schur form.

use num_core::Complex;
use num_rs::ndarray::NdArray;

use super::basic::inv;
use super::decomp::svdvals;
use super::glue::{finite, lin_alg, square};
use super::matfuncs::{rsf2csf, schur};
use crate::Result;

/// A matrix function's value: real when the argument was real and the result is (SciPy drops an imaginary part that is zero
/// within tolerance), else complex.
#[derive(Clone, Debug, PartialEq)]
pub enum MatrixValue {
    /// A real matrix.
    Real(NdArray<f64>),
    /// A complex matrix.
    Complex(NdArray<Complex<f64>>),
}

type C = Complex<f64>;

fn czero() -> C {
    Complex::new(0.0, 0.0)
}

/// The complex Schur form of a real matrix: `T` and `Z` as row-major vectors, and the order.
pub(super) fn complex_schur(a: &NdArray<f64>) -> Result<(Vec<C>, Vec<C>, usize)> {
    let n = square(a)?;
    finite(a)?;
    let (t, z) = schur(a)?;
    let (t, z) = rsf2csf(&t, &z)?;
    Ok((t.to_vec(), z.to_vec(), n))
}

/// `Z M Z^H` for row-major complex matrices.
pub(super) fn conjugate_by(z: &[C], m: &[C], n: usize) -> Vec<C> {
    let mut zm = vec![czero(); n * n];
    for i in 0..n {
        for k in 0..n {
            let a = z[i * n + k];
            for j in 0..n {
                zm[i * n + j] += a * m[k * n + j];
            }
        }
    }
    let mut out = vec![czero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = czero();
            for k in 0..n {
                acc += zm[i * n + k] * z[j * n + k].conj();
            }
            out[i * n + j] = acc;
        }
    }
    out
}

/// A complex result as real if the argument was real and the imaginary part is zero within SciPy's `_maybe_real` tolerance.
pub(super) fn maybe_real(data: Vec<C>, n: usize) -> Result<MatrixValue> {
    let tol = f64::EPSILON * 1e6;
    if data.iter().all(|z| z.im.abs() <= tol) {
        Ok(MatrixValue::Real(NdArray::from_vec(
            data.iter().map(|z| z.re).collect(),
            &[n, n],
        )?))
    } else {
        Ok(MatrixValue::Complex(NdArray::from_vec(data, &[n, n])?))
    }
}

/// `scipy.linalg.sqrtm(A)`: the principal square root, by the Schur method (Björck and Hammarling). The result is real when
/// `A` has no eigenvalue on the negative real axis.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs; `LinAlgError` if the Schur form does not converge.
pub fn sqrtm(a: &NdArray<f64>) -> Result<MatrixValue> {
    let n = square(a)?;
    finite(a)?;
    if n == 0 {
        return Ok(MatrixValue::Real(a.copy()));
    }
    if n == 1 {
        let x = a.to_vec()[0];
        return Ok(if x < 0.0 {
            MatrixValue::Complex(NdArray::from_vec(
                vec![Complex::new(0.0, (-x).sqrt())],
                &[1, 1],
            )?)
        } else {
            MatrixValue::Real(NdArray::from_vec(vec![x.sqrt()], &[1, 1])?)
        });
    }
    let (t, z, n) = complex_schur(a)?;
    let mut r = vec![czero(); n * n];
    for j in 0..n {
        r[j * n + j] = t[j * n + j].sqrt();
        for i in (0..j).rev() {
            let mut s = t[i * n + j];
            for k in i + 1..j {
                s -= r[i * n + k] * r[k * n + j];
            }
            r[i * n + j] = s / (r[i * n + i] + r[j * n + j]);
        }
    }
    let x = conjugate_by(&z, &r, n);
    let negative_real = (0..n).any(|i| t[i * n + i].im == 0.0 && t[i * n + i].re < 0.0);
    if negative_real {
        Ok(MatrixValue::Complex(NdArray::from_vec(x, &[n, n])?))
    } else {
        Ok(MatrixValue::Real(NdArray::from_vec(
            x.iter().map(|z| z.re).collect(),
            &[n, n],
        )?))
    }
}

/// `scipy.linalg.funm(A, func, disp=False)`: `func` of a matrix, by the Schur form and Parlett's recurrence; `func` is applied to
/// each eigenvalue. Returns the matrix and SciPy's estimate of the error.
///
/// # Errors
/// As [`sqrtm`].
pub fn funm(a: &NdArray<f64>, func: impl Fn(C) -> C) -> Result<(MatrixValue, f64)> {
    let (t, z, n) = complex_schur(a)?;
    if n == 0 {
        return Ok((MatrixValue::Real(a.copy()), 0.0));
    }
    let mut f = vec![czero(); n * n];
    for i in 0..n {
        f[i * n + i] = func(t[i * n + i]);
    }
    let mut minden = t[0].norm();
    for p in 1..n {
        for i in 1..=n - p {
            let j = i + p;
            let mut s = t[(i - 1) * n + j - 1] * (f[(j - 1) * n + j - 1] - f[(i - 1) * n + i - 1]);
            let mut val = czero();
            for k in i..j - 1 {
                val += t[(i - 1) * n + k] * f[k * n + j - 1];
            }
            for k in i..j - 1 {
                val -= f[(i - 1) * n + k] * t[k * n + j - 1];
            }
            s += val;
            let den = t[(j - 1) * n + j - 1] - t[(i - 1) * n + i - 1];
            if den != czero() {
                s /= den;
            }
            f[(i - 1) * n + j - 1] = s;
            minden = minden.min(den.norm());
        }
    }
    let out = conjugate_by(&z, &f, n);
    let value = maybe_real(out.clone(), n)?;
    let tol = f64::EPSILON;
    if minden == 0.0 {
        minden = tol;
    }
    // 1-norm of the strictly upper triangle of T
    let norm1 = (0..n)
        .map(|j| (0..j).map(|i| t[i * n + j].norm()).sum::<f64>())
        .fold(0.0, f64::max);
    let mut err = 1.0_f64.min(tol.max(tol / minden * norm1));
    if out.iter().all(|z| !z.re.is_finite() || !z.im.is_finite()) {
        err = f64::INFINITY;
    }
    Ok((value, err))
}

/// `scipy.linalg.signm(A)`: the matrix sign function of a real matrix.
///
/// # Errors
/// As [`sqrtm`]; `LinAlgError` if the iteration meets a singular matrix.
pub fn signm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let n = square(a)?;
    let eps = f64::EPSILON;
    let amax = a.to_vec().iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let c = 1e3 * eps * amax;
    let rounded_sign = move |x: C| {
        let rx = x.re;
        let v = if rx.abs() > c { rx } else { 0.0 };
        Complex::new(
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            },
            0.0,
        )
    };
    let (value, errest) = funm(a, rounded_sign)?;
    let real = |v: MatrixValue| match v {
        MatrixValue::Real(r) => Ok(r),
        MatrixValue::Complex(c) => {
            NdArray::from_vec(c.to_vec().iter().map(|z| z.re).collect(), &[n, n])
        }
    };
    let errtol = 1e3 * eps;
    if errest < errtol {
        return real(value);
    }
    let max_sv = svdvals(a)?.to_vec().iter().copied().fold(0.0, f64::max);
    let cc = 0.5 / max_sv;
    let eye = num_rs::eye::<f64>(n, None, 0);
    let mut s0 = a.zip_with(&eye.map(|&v| v * cc), |&x, &y| x + y)?;
    let mut prev = errest;
    let mut err = errest;
    for _ in 0..100 {
        let is0 = inv(&s0)?;
        s0 = s0.zip_with(&is0, |&x, &y| 0.5 * (x + y))?;
        let s2 = num_rs::linalg::matmul(&s0, &s0)?;
        let pp = s2.zip_with(&s0, |&x, &y| 0.5 * (x + y))?;
        let diff = num_rs::linalg::matmul(&pp, &pp)?.zip_with(&pp, |&x, &y| x - y)?;
        err = num_rs::linalg::norm(&diff, Some(num_rs::linalg::NormOrd::P(1.0)), None, false)
            .map_err(|e| lin_alg(e.message().to_string()))?
            .to_vec()[0];
        if err < errtol || prev == err {
            break;
        }
        prev = err;
    }
    let _ = err;
    Ok(s0)
}
