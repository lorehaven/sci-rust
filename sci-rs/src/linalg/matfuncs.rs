//! `scipy.linalg`'s Schur and Hessenberg forms and the matrix functions: `expm`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`,
//! `tanhm`, `sqrtm`, `funm`, `signm`, and `khatri_rao`.
//!
//! The matrices are square, two-dimensional `f64` arrays (the complex results are `Complex<f64>`). `expm` is the scaling and
//! squaring method with Padé approximants of order 3 to 13, chosen by the 1-norm (Higham 2005; Al-Mohy and Higham 2009).

use std::ops::{Add, Div, Mul, Neg, Sub};

use lapack_rs::options::{EigJob, SortEig};
use num_core::Complex;
use num_rs::ndarray::NdArray;

use super::basic::{AssumeA, solve};
use super::glue::{
    dim, finite, from_fortran, from_lapack, lin_alg, square, to_fortran, value_error, work, zeros2,
};
use crate::Result;

// ---------------------------------------------------------------------------------------------------------------------
// dense arithmetic on `f64` and `Complex<f64>`

/// What the dense routines below need of a number.
trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn real(x: f64) -> Self;
    fn modulus(self) -> f64;
}

impl Scalar for f64 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn real(x: f64) -> Self {
        x
    }
    fn modulus(self) -> f64 {
        self.abs()
    }
}

impl Scalar for Complex<f64> {
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }
    fn one() -> Self {
        Complex::new(1.0, 0.0)
    }
    fn real(x: f64) -> Self {
        Complex::new(x, 0.0)
    }
    fn modulus(self) -> f64 {
        self.norm()
    }
}

/// A square matrix in row-major order.
#[derive(Clone)]
struct Mat<T> {
    n: usize,
    d: Vec<T>,
}

impl<T: Scalar> Mat<T> {
    fn identity(n: usize) -> Self {
        let mut d = vec![T::zero(); n * n];
        for i in 0..n {
            d[i * n + i] = T::one();
        }
        Self { n, d }
    }

    fn mul(&self, o: &Self) -> Self {
        let n = self.n;
        let mut d = vec![T::zero(); n * n];
        for i in 0..n {
            for k in 0..n {
                let a = self.d[i * n + k];
                for j in 0..n {
                    d[i * n + j] = d[i * n + j] + a * o.d[k * n + j];
                }
            }
        }
        Self { n, d }
    }

    fn scaled(&self, s: T) -> Self {
        Self {
            n: self.n,
            d: self.d.iter().map(|&x| x * s).collect(),
        }
    }

    fn plus(&self, o: &Self) -> Self {
        Self {
            n: self.n,
            d: self.d.iter().zip(&o.d).map(|(&a, &b)| a + b).collect(),
        }
    }

    fn minus(&self, o: &Self) -> Self {
        Self {
            n: self.n,
            d: self.d.iter().zip(&o.d).map(|(&a, &b)| a - b).collect(),
        }
    }

    /// The largest column sum of absolute values.
    fn norm1(&self) -> f64 {
        (0..self.n)
            .map(|j| {
                (0..self.n)
                    .map(|i| self.d[i * self.n + j].modulus())
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    }

    /// `self^-1 rhs` by LU with partial pivoting.
    fn solve(&self, rhs: &Self) -> Option<Self> {
        let n = self.n;
        let (mut a, mut b) = (self.d.clone(), rhs.d.clone());
        for k in 0..n {
            let p = (k..n).max_by(|&i, &j| {
                a[i * n + k]
                    .modulus()
                    .partial_cmp(&a[j * n + k].modulus())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })?;
            if a[p * n + k].modulus() == 0.0 {
                return None;
            }
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                    b.swap(k * n + j, p * n + j);
                }
            }
            for i in k + 1..n {
                let f = a[i * n + k] / a[k * n + k];
                for j in k..n {
                    a[i * n + j] = a[i * n + j] - f * a[k * n + j];
                }
                for j in 0..n {
                    b[i * n + j] = b[i * n + j] - f * b[k * n + j];
                }
            }
        }
        for i in (0..n).rev() {
            for j in 0..n {
                let mut acc = b[i * n + j];
                for k in i + 1..n {
                    acc = acc - a[i * n + k] * b[k * n + j];
                }
                b[i * n + j] = acc / a[i * n + i];
            }
        }
        Some(Self { n, d: b })
    }
}

/// `exp(a)` by scaling and squaring with a Padé approximant.
fn expm_dense<T: Scalar>(a: &Mat<T>) -> Result<Mat<T>> {
    const THETA: [f64; 4] = [
        1.495_585_217_958_292e-2,
        2.539_398_330_063_23e-1,
        9.504_178_996_162_932e-1,
        2.097_847_961_257_068,
    ];
    const THETA13: f64 = 5.371_920_351_148_152;
    const B3: [f64; 4] = [120.0, 60.0, 12.0, 1.0];
    const B5: [f64; 6] = [30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0];
    const B7: [f64; 8] = [
        17_297_280.0,
        8_648_640.0,
        1_995_840.0,
        277_200.0,
        25_200.0,
        1512.0,
        56.0,
        1.0,
    ];
    const B9: [f64; 10] = [
        17_643_225_600.0,
        8_821_612_800.0,
        2_075_673_600.0,
        302_702_400.0,
        30_270_240.0,
        2_162_160.0,
        110_880.0,
        3960.0,
        90.0,
        1.0,
    ];
    const B13: [f64; 14] = [
        64_764_752_532_480_000.0,
        32_382_376_266_240_000.0,
        7_771_770_303_897_600.0,
        1_187_353_796_428_800.0,
        129_060_195_264_000.0,
        10_559_470_521_600.0,
        670_442_572_800.0,
        33_522_128_640.0,
        1_323_241_920.0,
        40_840_800.0,
        960_960.0,
        16_380.0,
        182.0,
        1.0,
    ];
    let n = a.n;
    let id = Mat::<T>::identity(n);
    let norm = a.norm1();
    let low = |b: &[f64], a: &Mat<T>| -> Option<Mat<T>> {
        // orders 3, 5, 7, 9: U = A (b1 I + b3 A2 + ...), V = b0 I + b2 A2 + ...
        let a2 = a.mul(a);
        let mut powers = vec![id.clone(), a2.clone()];
        while powers.len() <= (b.len() - 1) / 2 {
            let next = powers.last()?.mul(&a2);
            powers.push(next);
        }
        let mut u = Mat {
            n,
            d: vec![T::zero(); n * n],
        };
        let mut v = u.clone();
        for (k, p) in powers.iter().enumerate() {
            u = u.plus(&p.scaled(T::real(b[2 * k + 1])));
            v = v.plus(&p.scaled(T::real(b[2 * k])));
        }
        let u = a.mul(&u);
        v.minus(&u).solve(&v.plus(&u))
    };
    for (theta, b) in THETA.iter().zip([&B3[..], &B5[..], &B7[..], &B9[..]]) {
        if norm <= *theta {
            return low(b, a).ok_or_else(|| lin_alg("singular matrix in expm"));
        }
    }
    let s = if norm > THETA13 {
        (norm / THETA13).log2().ceil().max(0.0) as i32
    } else {
        0
    };
    let a = a.scaled(T::real(0.5_f64.powi(s)));
    let (a2, a4) = (a.mul(&a), a.mul(&a.mul(&a)).mul(&a));
    let a6 = a4.mul(&a2);
    let b = B13;
    let comb = |c: [(f64, &Mat<T>); 3], tail: [(f64, &Mat<T>); 3]| -> Mat<T> {
        let first = c.iter().fold(
            Mat {
                n,
                d: vec![T::zero(); n * n],
            },
            |acc, (k, m)| acc.plus(&m.scaled(T::real(*k))),
        );
        let rest = tail.iter().fold(
            Mat {
                n,
                d: vec![T::zero(); n * n],
            },
            |acc, (k, m)| acc.plus(&m.scaled(T::real(*k))),
        );
        a6.mul(&first).plus(&rest)
    };
    let u_inner = comb(
        [(b[13], &a6), (b[11], &a4), (b[9], &a2)],
        [(b[7], &a6), (b[5], &a4), (b[3], &a2)],
    )
    .plus(&id.scaled(T::real(b[1])));
    let u = a.mul(&u_inner);
    let v = comb(
        [(b[12], &a6), (b[10], &a4), (b[8], &a2)],
        [(b[6], &a6), (b[4], &a4), (b[2], &a2)],
    )
    .plus(&id.scaled(T::real(b[0])));
    let mut r = v
        .minus(&u)
        .solve(&v.plus(&u))
        .ok_or_else(|| lin_alg("singular matrix in expm"))?;
    for _ in 0..s {
        r = r.mul(&r);
    }
    Ok(r)
}

fn real_mat(a: &NdArray<f64>) -> Result<Mat<f64>> {
    let n = square(a).map_err(|_| lin_alg("Last 2 dimensions of the array must be square"))?;
    finite(a)?;
    Ok(Mat { n, d: a.to_vec() })
}

fn to_array<T: Clone>(m: &Mat<T>) -> Result<NdArray<T>> {
    NdArray::from_vec(m.d.clone(), &[m.n, m.n])
}

/// `scipy.linalg.expm(A)`: the matrix exponential.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs; `LinAlgError` if the Padé denominator is singular.
pub fn expm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let m = real_mat(a)?;
    if m.n == 0 {
        return Ok(a.copy());
    }
    to_array(&expm_dense(&m)?)
}

/// `exp(i A)` for a real `A`, as a complex matrix.
fn expm_i(a: &NdArray<f64>) -> Result<Mat<Complex<f64>>> {
    let m = real_mat(a)?;
    let ia = Mat {
        n: m.n,
        d: m.d.iter().map(|&x| Complex::new(0.0, x)).collect(),
    };
    expm_dense(&ia)
}

/// `scipy.linalg.cosm(A)`: the matrix cosine, `Re exp(i A)`.
///
/// # Errors
/// As [`expm`].
pub fn cosm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let e = expm_i(a)?;
    NdArray::from_vec(e.d.iter().map(|z| z.re).collect(), &[e.n, e.n])
}

/// `scipy.linalg.sinm(A)`: the matrix sine, `Im exp(i A)`.
///
/// # Errors
/// As [`expm`].
pub fn sinm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let e = expm_i(a)?;
    NdArray::from_vec(e.d.iter().map(|z| z.im).collect(), &[e.n, e.n])
}

/// `scipy.linalg.tanm(A)`: the matrix tangent, `cosm(A)^-1 sinm(A)`.
///
/// # Errors
/// As [`expm`]; `LinAlgError` if the cosine is singular.
pub fn tanm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    solve(&cosm(a)?, &sinm(a)?, AssumeA::General, false, false)
}

fn hyperbolic(a: &NdArray<f64>, sign: f64) -> Result<NdArray<f64>> {
    let m = real_mat(a)?;
    let neg = Mat {
        n: m.n,
        d: m.d.iter().map(|&x| -x).collect(),
    };
    let (e, einv) = (expm_dense(&m)?, expm_dense(&neg)?);
    let half = 0.5;
    let d =
        e.d.iter()
            .zip(&einv.d)
            .map(|(&p, &q)| half * (p + sign * q))
            .collect();
    NdArray::from_vec(d, &[m.n, m.n])
}

/// `scipy.linalg.coshm(A)`: the matrix hyperbolic cosine.
///
/// # Errors
/// As [`expm`].
pub fn coshm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    hyperbolic(a, 1.0)
}

/// `scipy.linalg.sinhm(A)`: the matrix hyperbolic sine.
///
/// # Errors
/// As [`expm`].
pub fn sinhm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    hyperbolic(a, -1.0)
}

/// `scipy.linalg.tanhm(A)`: the matrix hyperbolic tangent.
///
/// # Errors
/// As [`expm`]; `LinAlgError` if the cosine is singular.
pub fn tanhm(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    solve(&coshm(a)?, &sinhm(a)?, AssumeA::General, false, false)
}

// ---------------------------------------------------------------------------------------------------------------------
// Schur and Hessenberg

/// `scipy.linalg.schur(a)` (real output): the real Schur form `T` (quasi-upper triangular) and the orthogonal `Z` with
/// `a = Z T Z^T`.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge; `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn schur(a: &NdArray<f64>) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let n = square(a)?;
    finite(a)?;
    if n == 0 {
        return Ok((a.copy(), a.copy()));
    }
    let mut fa = to_fortran(a)?;
    let (mut wr, mut wi) = (work(n), work(n));
    let mut vs = zeros2(n, n);
    let mut sdim = 0;
    let lwork =
        usize::try_from(lapack_rs::gees::dgees_work_size(EigJob::Vectors, dim(n))).unwrap_or(1);
    let mut w = work(lwork);
    let mut bwork = vec![false; n];
    let info = lapack_rs::gees::dgees(
        EigJob::Vectors,
        SortEig::NotSorted,
        |_, _| false,
        dim(n),
        &mut fa,
        dim(n),
        &mut sdim,
        &mut wr,
        &mut wi,
        &mut vs,
        dim(n),
        &mut w,
        &mut bwork,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("Schur form did not converge"));
    }
    Ok((from_fortran(&fa, n, n, n)?, from_fortran(&vs, n, n, n)?))
}

/// A pair of complex matrices (a Schur form and its vectors).
pub type ComplexPair = (NdArray<Complex<f64>>, NdArray<Complex<f64>>);

/// `scipy.linalg.rsf2csf(T, Z)`: the real Schur form and its vectors turned into the complex (upper triangular) Schur form.
///
/// # Errors
/// `ValueError` if `T` and `Z` are not square matrices of the same order.
pub fn rsf2csf(t: &NdArray<f64>, z: &NdArray<f64>) -> Result<ComplexPair> {
    let n = square(t)?;
    if square(z)? != n {
        return Err(value_error("matrix dimensions of T and Z must agree"));
    }
    let to_c = |a: &NdArray<f64>| {
        a.to_vec()
            .into_iter()
            .map(|x| Complex::new(x, 0.0))
            .collect::<Vec<_>>()
    };
    let (mut tc, mut zc) = (to_c(t), to_c(z));
    let zero = Complex::new(0.0, 0.0);
    for m in (1..n).rev() {
        if tc[m * n + m - 1] != zero {
            // the eigenvalue of the 2 by 2 block, first of the pair
            let block = NdArray::from_vec(
                vec![
                    tc[(m - 1) * n + m - 1].re,
                    tc[(m - 1) * n + m].re,
                    tc[m * n + m - 1].re,
                    tc[m * n + m].re,
                ],
                &[2, 2],
            )?;
            let mu0 = num_rs::linalg::eigvals(&block)
                .map_err(|e| lin_alg(e.message().to_string()))?
                .to_vec()[0]
                - tc[m * n + m];
            // r = norm([mu0, T[m, m-1]]) as a vector of two numbers
            let r = (mu0.norm_sqr() + tc[m * n + m - 1].norm_sqr()).sqrt();
            let c = Complex::new(mu0.re / r, mu0.im / r);
            let s = Complex::new(tc[m * n + m - 1].re / r, 0.0);
            // G = [[conj(c), s], [-s, c]]
            let g = [[c.conj(), s], [-s, c]];
            for j in m - 1..n {
                let (a, b) = (tc[(m - 1) * n + j], tc[m * n + j]);
                tc[(m - 1) * n + j] = g[0][0] * a + g[0][1] * b;
                tc[m * n + j] = g[1][0] * a + g[1][1] * b;
            }
            let gh = [
                [g[0][0].conj(), g[1][0].conj()],
                [g[0][1].conj(), g[1][1].conj()],
            ];
            for i in 0..=m {
                let (a, b) = (tc[i * n + m - 1], tc[i * n + m]);
                tc[i * n + m - 1] = a * gh[0][0] + b * gh[1][0];
                tc[i * n + m] = a * gh[0][1] + b * gh[1][1];
            }
            for i in 0..n {
                let (a, b) = (zc[i * n + m - 1], zc[i * n + m]);
                zc[i * n + m - 1] = a * gh[0][0] + b * gh[1][0];
                zc[i * n + m] = a * gh[0][1] + b * gh[1][1];
            }
            tc[m * n + m - 1] = zero;
        }
    }
    Ok((
        NdArray::from_vec(tc, &[n, n])?,
        NdArray::from_vec(zc, &[n, n])?,
    ))
}

/// `scipy.linalg.hessenberg(a, calc_q)`: the upper Hessenberg form `H` and, if asked, the orthogonal `Q` with `a = Q H Q^T`.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn hessenberg(a: &NdArray<f64>, calc_q: bool) -> Result<(NdArray<f64>, Option<NdArray<f64>>)> {
    let n = square(a)?;
    finite(a)?;
    if n == 0 {
        return Ok((a.copy(), calc_q.then(|| a.copy())));
    }
    let mut fa = to_fortran(a)?;
    let mut tau = work(n);
    let lwork = usize::try_from(lapack_rs::gehrd::dgehrd_work_size(dim(n), 1, dim(n))).unwrap_or(1);
    let mut w = work(lwork);
    lapack_rs::gehrd::dgehrd(dim(n), 1, dim(n), &mut fa, dim(n), &mut tau, &mut w)
        .map_err(|e| from_lapack(&e))?;
    let reflected = from_fortran(&fa, n, n, n)?;
    let mut hd = reflected.to_vec();
    let q = if calc_q {
        let mut fq = to_fortran(&reflected)?;
        let lw = usize::try_from(lapack_rs::orghr::dorghr_work_size(1, dim(n))).unwrap_or(1);
        let mut w = work(lw);
        lapack_rs::orghr::dorghr(dim(n), 1, dim(n), &mut fq, dim(n), &tau, &mut w)
            .map_err(|e| from_lapack(&e))?;
        Some(from_fortran(&fq, n, n, n)?)
    } else {
        None
    };
    for i in 0..n {
        for j in 0..n {
            if i > j + 1 {
                hd[i * n + j] = 0.0;
            }
        }
    }
    Ok((NdArray::from_vec(hd, &[n, n])?, q))
}

/// `scipy.linalg.khatri_rao(a, b)`: the column-wise Kronecker product of two matrices with the same number of columns.
///
/// # Errors
/// `ValueError` if the arrays are not two-dimensional or have different numbers of columns.
pub fn khatri_rao(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<NdArray<f64>> {
    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(value_error("The both arrays should be 2-dimensional."));
    }
    let (ra, k) = (a.shape()[0], a.shape()[1]);
    let rb = b.shape()[0];
    if b.shape()[1] != k {
        return Err(value_error(
            "The number of columns for both arrays should be equal.",
        ));
    }
    let (ad, bd) = (a.to_vec(), b.to_vec());
    let mut out = Vec::with_capacity(ra * rb * k);
    for i in 0..ra {
        for j in 0..rb {
            for c in 0..k {
                out.push(ad[i * k + c] * bd[j * k + c]);
            }
        }
    }
    NdArray::from_vec(out, &[ra * rb, k])
}
