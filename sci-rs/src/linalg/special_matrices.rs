//! `scipy.linalg`'s special matrices: Toeplitz, circulant, Hankel, Hadamard, Leslie, block diagonal, companion, Helmert,
//! Hilbert and its inverse, Pascal and its inverse, the DFT matrix, Fiedler and its companion, and the convolution matrix.
//!
//! Inputs are one-dimensional (a scalar counts as one element, as `numpy.atleast_1d` makes it); SciPy's extra batch dimensions
//! are not taken. The element type is `f64` where SciPy computes with floats, and generic where the construction only moves
//! elements.

use num_core::Complex;
use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

fn value_error<T>(message: &str) -> Result<T> {
    Err(NumError::new(ErrorKind::Value, message))
}

/// The elements of a one-dimensional array, or of a scalar.
fn flat<T: Clone>(a: &NdArray<T>) -> Result<Vec<T>> {
    if a.ndim() > 1 {
        return value_error("expected a one-dimensional array");
    }
    Ok(a.to_vec())
}

fn matrix<T>(data: Vec<T>, rows: usize, cols: usize) -> Result<NdArray<T>> {
    NdArray::from_vec(data, &[rows, cols])
}

/// The conjugate, for the element types `toeplitz` takes.
pub trait Conjugate: Clone {
    /// The complex conjugate (the value itself for a real type).
    fn conjugate(&self) -> Self;
}

macro_rules! real_conjugate {
    ($($t:ty),*) => {$(impl Conjugate for $t { fn conjugate(&self) -> Self { self.clone() } })*};
}
real_conjugate!(
    f64, f32, i64, i32, u64, u32, i8, i16, u8, u16, isize, usize, bool
);

impl Conjugate for Complex<f64> {
    fn conjugate(&self) -> Self {
        Complex::new(self.re, -self.im)
    }
}

/// `scipy.linalg.toeplitz(c, r)`: the matrix with first column `c` and first row `r` (`c` conjugated if there is no `r`; the
/// first element of `r` is ignored).
///
/// # Errors
/// `ValueError` for an input of more than one dimension.
pub fn toeplitz<T: Conjugate>(c: &NdArray<T>, r: Option<&NdArray<T>>) -> Result<NdArray<T>> {
    let c = flat(c)?;
    let r = match r {
        Some(r) => flat(r)?,
        None => c.iter().map(Conjugate::conjugate).collect(),
    };
    let (m, n) = (c.len(), r.len());
    let mut data = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            data.push(if i >= j {
                c[i - j].clone()
            } else {
                r[j - i].clone()
            });
        }
    }
    matrix(data, m, n)
}

/// `scipy.linalg.circulant(c)`: the matrix whose first column is `c` and whose columns are cyclic shifts of it.
///
/// # Errors
/// `ValueError` for an input of more than one dimension.
pub fn circulant<T: Clone>(c: &NdArray<T>) -> Result<NdArray<T>> {
    let c = flat(c)?;
    let n = c.len();
    let mut data = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            data.push(c[(i + n - j) % n].clone());
        }
    }
    matrix(data, n, n)
}

/// `scipy.linalg.hankel(c, r)`: the matrix with first column `c` and last row `r` (zeros after `c` if there is no `r`; the first
/// element of `r` is ignored).
///
/// # Errors
/// `ValueError` for an input of more than one dimension.
pub fn hankel<T: Clone + num_core::Zero>(
    c: &NdArray<T>,
    r: Option<&NdArray<T>>,
) -> Result<NdArray<T>> {
    let c = flat(c)?;
    let r = match r {
        Some(r) => flat(r)?,
        None => vec![T::zero(); c.len()],
    };
    let (m, n) = (c.len(), r.len());
    let mut data = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            data.push(if i + j < m {
                c[i + j].clone()
            } else {
                r[i + j - m + 1].clone()
            });
        }
    }
    matrix(data, m, n)
}

/// `scipy.linalg.hadamard(n)`: the Sylvester Hadamard matrix of order `n`, a power of two.
///
/// # Errors
/// `ValueError` unless `n` is a power of two.
pub fn hadamard(n: usize) -> Result<NdArray<i64>> {
    if n == 0 || !n.is_power_of_two() {
        return value_error("n must be a positive integer, and n must be a power of 2");
    }
    let mut data = vec![0_i64; n * n];
    for i in 0..n {
        for j in 0..n {
            // H[i][j] = (-1)^popcount(i & j)
            data[i * n + j] = if (i & j).count_ones().is_multiple_of(2) {
                1
            } else {
                -1
            };
        }
    }
    matrix(data, n, n)
}

/// `scipy.linalg.leslie(f, s)`: the Leslie matrix of fecundity rates `f` and survival rates `s`.
///
/// # Errors
/// `ValueError` unless `s` has one element fewer than `f`, and at least one.
pub fn leslie(f: &NdArray<f64>, s: &NdArray<f64>) -> Result<NdArray<f64>> {
    let (f, s) = (flat(f)?, flat(s)?);
    if f.len() != s.len() + 1 {
        return value_error(
            "Incorrect lengths for f and s. The length of s along the last axis must be one less than the length of f.",
        );
    }
    if s.is_empty() {
        return value_error("The length of s must be at least 1.");
    }
    let n = f.len();
    let mut a = vec![0.0; n * n];
    a[..n].copy_from_slice(&f);
    for (i, &v) in s.iter().enumerate() {
        a[(i + 1) * n + i] += v;
    }
    matrix(a, n, n)
}

/// `scipy.linalg.block_diag(*arrs)`: the matrix with the arrays (matrices; a vector is a row) down its diagonal and zeros
/// elsewhere. No arrays give a `1` by `0` matrix.
///
/// # Errors
/// `ValueError` for an array of more than two dimensions.
pub fn block_diag<T: Clone + num_core::Zero>(arrs: &[&NdArray<T>]) -> Result<NdArray<T>> {
    if arrs.is_empty() {
        return matrix(Vec::new(), 1, 0);
    }
    let mut blocks = Vec::with_capacity(arrs.len());
    for a in arrs {
        let (rows, cols) = match a.shape() {
            [] => (1, 1),
            [n] => (1, *n),
            [r, c] => (*r, *c),
            _ => return value_error("arguments in the block_diag must be at most 2-dimensional"),
        };
        blocks.push((a.to_vec(), rows, cols));
    }
    let (rows, cols) = (
        blocks.iter().map(|b| b.1).sum::<usize>(),
        blocks.iter().map(|b| b.2).sum::<usize>(),
    );
    let mut out = vec![T::zero(); rows * cols];
    let (mut r0, mut c0) = (0, 0);
    for (data, r, c) in blocks {
        for i in 0..r {
            for j in 0..c {
                out[(r0 + i) * cols + c0 + j] = data[i * c + j].clone();
            }
        }
        r0 += r;
        c0 += c;
    }
    matrix(out, rows, cols)
}

/// `scipy.linalg.companion(a)`: the companion matrix of the polynomial with coefficients `a`, highest power first.
///
/// # Errors
/// `ValueError` if `a` has fewer than two elements or begins with zero.
pub fn companion(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let a = flat(a)?;
    let n = a.len();
    if n < 2 {
        return value_error("The length of `a` along the last axis must be at least 2.");
    }
    if a[0] == 0.0 {
        return value_error(
            "The first coefficient(s) of `a` (i.e. elements of `a[..., 0]`) must not be zero.",
        );
    }
    let m = n - 1;
    let mut c = vec![0.0; m * m];
    for j in 0..m {
        c[j] = -a[j + 1] / (1.0 * a[0]);
    }
    for i in 1..m {
        c[i * m + i - 1] = 1.0;
    }
    matrix(c, m, m)
}

/// `scipy.linalg.helmert(n, full)`: the Helmert matrix of order `n`, without its first row (the constant one) unless `full`.
///
/// # Errors
/// Never in practice.
pub fn helmert(n: usize, full: bool) -> Result<NdArray<f64>> {
    // H = tril(ones, -1) - diag(arange(n)), its first row set to 1, each row divided by sqrt(i * (i + 1)) (n for the first)
    let mut h = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let below = if i > j { 1.0 } else { 0.0 };
            let diag = if i == j { i as f64 } else { 0.0 };
            h[i * n + j] = below - diag;
        }
    }
    h.iter_mut().take(n).for_each(|v| *v = 1.0);
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        let d = if i == 0 {
            n as f64
        } else {
            (i * (i + 1)) as f64
        };
        let s = d.sqrt();
        for j in 0..n {
            out.push(h[i * n + j] / s);
        }
    }
    if full || n == 0 {
        matrix(out, n, n)
    } else {
        matrix(out[n..].to_vec(), n - 1, n)
    }
}

/// `scipy.linalg.hilbert(n)`: the Hilbert matrix, `1 / (i + j + 1)`.
///
/// # Errors
/// Never in practice.
pub fn hilbert(n: usize) -> Result<NdArray<f64>> {
    let len = (2 * n).saturating_sub(1);
    let values: Vec<f64> = (0..len).map(|i| 1.0 / (1.0 + i as f64)).collect();
    let mut data = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            data.push(values[i + j]);
        }
    }
    matrix(data, n, n)
}

/// Binomial coefficient, exactly, in 128-bit integers (`None` on overflow).
fn comb(n: u64, k: u64) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut r: u128 = 1;
    for i in 0..k {
        r = r.checked_mul(u128::from(n - i))? / u128::from(i + 1);
    }
    Some(r)
}

/// `scipy.linalg.invhilbert(n)`: the inverse of the Hilbert matrix, as floats.
///
/// # Errors
/// `ValueError` for an `n` whose entries do not fit 128-bit integers (about 40).
pub fn invhilbert(n: usize) -> Result<NdArray<f64>> {
    let exact = invhilbert_exact(n)?;
    Ok(exact.map(|&v| v as f64))
}

/// `scipy.linalg.invhilbert(n, exact=True)`: the inverse of the Hilbert matrix in integers (SciPy gives Python integers beyond
/// 14; these are 128-bit).
///
/// # Errors
/// `ValueError` for an `n` whose entries do not fit 128-bit integers.
pub fn invhilbert_exact(n: usize) -> Result<NdArray<i128>> {
    let too_big = || NumError::new(ErrorKind::Value, "n is too large for 128-bit integers");
    let mut data = vec![0_i128; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = (i + j) as u64;
            let (nu, iu, ju) = (n as u64, i as u64, j as u64);
            let a = comb(nu + iu, nu - ju - 1).ok_or_else(too_big)?;
            let b = comb(nu + ju, nu - iu - 1).ok_or_else(too_big)?;
            let c = comb(s, iu).ok_or_else(too_big)?;
            let mut v = i128::from(s + 1);
            for f in [a, b, c, c] {
                v = v
                    .checked_mul(i128::try_from(f).map_err(|_| too_big())?)
                    .ok_or_else(too_big)?;
            }
            if s % 2 == 1 {
                v = -v;
            }
            data[i * n + j] = v;
            data[j * n + i] = v;
        }
    }
    matrix(data, n, n)
}

/// Which triangle or the symmetric product `pascal` and `invpascal` give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PascalKind {
    /// `'symmetric'`.
    Symmetric,
    /// `'lower'`.
    Lower,
    /// `'upper'`.
    Upper,
}

impl PascalKind {
    /// Parses SciPy's `kind` argument.
    ///
    /// # Errors
    /// `ValueError` for anything but `"symmetric"`, `"lower"` and `"upper"`.
    pub fn parse(kind: &str) -> Result<Self> {
        match kind {
            "symmetric" => Ok(Self::Symmetric),
            "lower" => Ok(Self::Lower),
            "upper" => Ok(Self::Upper),
            _ => value_error("kind must be 'symmetric', 'lower', or 'upper'"),
        }
    }
}

/// `scipy.linalg.pascal(n, kind, exact=True)`: the Pascal matrix, in 128-bit integers.
///
/// # Errors
/// `ValueError` for an `n` whose entries do not fit.
pub fn pascal_exact(n: usize, kind: PascalKind) -> Result<NdArray<u128>> {
    let too_big = || NumError::new(ErrorKind::Value, "n is too large for 128-bit integers");
    let mut lower = vec![0_u128; n * n];
    for i in 0..n {
        for j in 0..=i {
            lower[i * n + j] = comb(i as u64, j as u64).ok_or_else(too_big)?;
        }
    }
    let data = match kind {
        PascalKind::Lower => lower,
        PascalKind::Upper => (0..n * n).map(|p| lower[(p % n) * n + p / n]).collect(),
        PascalKind::Symmetric => {
            let mut p = vec![0_u128; n * n];
            for i in 0..n {
                for j in 0..n {
                    let mut s: u128 = 0;
                    for k in 0..n {
                        s = s
                            .checked_add(
                                lower[i * n + k]
                                    .checked_mul(lower[j * n + k])
                                    .ok_or_else(too_big)?,
                            )
                            .ok_or_else(too_big)?;
                    }
                    p[i * n + j] = s;
                }
            }
            p
        }
    };
    matrix(data, n, n)
}

/// `scipy.linalg.pascal(n, kind, exact=False)`: the Pascal matrix as floats.
///
/// # Errors
/// `ValueError` for an `n` whose entries do not fit 128-bit integers.
pub fn pascal(n: usize, kind: PascalKind) -> Result<NdArray<f64>> {
    Ok(pascal_exact(n, kind)?.map(|&v| v as f64))
}

/// `scipy.linalg.invpascal(n, kind, exact=True)`: the inverse of the Pascal matrix, in 128-bit integers.
///
/// # Errors
/// `ValueError` for an `n` whose entries do not fit.
pub fn invpascal_exact(n: usize, kind: PascalKind) -> Result<NdArray<i128>> {
    let too_big = || NumError::new(ErrorKind::Value, "n is too large for 128-bit integers");
    let mut data = vec![0_i128; n * n];
    match kind {
        PascalKind::Symmetric => {
            for i in 0..n {
                for j in 0..=i {
                    let mut v: i128 = 0;
                    for k in 0..(n - i) {
                        let a = comb((i + k) as u64, k as u64).ok_or_else(too_big)?;
                        let b = comb((i + k) as u64, (i + k - j) as u64).ok_or_else(too_big)?;
                        let prod = a.checked_mul(b).ok_or_else(too_big)?;
                        v = v
                            .checked_add(i128::try_from(prod).map_err(|_| too_big())?)
                            .ok_or_else(too_big)?;
                    }
                    if (i - j) % 2 == 1 {
                        v = -v;
                    }
                    data[i * n + j] = v;
                    data[j * n + i] = v;
                }
            }
        }
        _ => {
            let p = pascal_exact(n, kind)?;
            let p = p.to_vec();
            for i in 0..n {
                for j in 0..n {
                    let sign = if (i.abs_diff(j)) % 2 == 1 { -1 } else { 1 };
                    // the Toeplitz matrix of (-1)^k has (-1)^|i-j| everywhere
                    data[i * n + j] = sign * i128::try_from(p[i * n + j]).map_err(|_| too_big())?;
                }
            }
        }
    }
    matrix(data, n, n)
}

/// `scipy.linalg.invpascal(n, kind, exact=False)`: the inverse of the Pascal matrix as floats.
///
/// # Errors
/// `ValueError` for an `n` whose entries do not fit 128-bit integers.
pub fn invpascal(n: usize, kind: PascalKind) -> Result<NdArray<f64>> {
    if kind == PascalKind::Symmetric {
        return Ok(invpascal_exact(n, kind)?.map(|&v| v as f64));
    }
    // SciPy multiplies the float Pascal matrix by the Toeplitz matrix of (-1)^k, so that a zero beside a negative sign is -0.0
    let p = pascal(n, kind)?.to_vec();
    let data = (0..n * n)
        .map(|q| {
            let sign = if (q / n).abs_diff(q % n) % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            p[q] * sign
        })
        .collect();
    matrix(data, n, n)
}

/// How `dft` scales its matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DftScale {
    /// `None`: no scaling.
    None,
    /// `'sqrtn'`: divided by `sqrt(n)`, which makes the matrix unitary.
    SqrtN,
    /// `'n'`: divided by `n`, which makes it the inverse transform's matrix.
    N,
}

impl DftScale {
    /// Parses SciPy's `scale` argument (`None`, `"sqrtn"`, `"n"`).
    ///
    /// # Errors
    /// `ValueError` for any other string.
    pub fn parse(scale: &str) -> Result<Self> {
        match scale {
            "sqrtn" => Ok(Self::SqrtN),
            "n" => Ok(Self::N),
            _ => value_error("scale must be None, 'sqrtn', or 'n'"),
        }
    }
}

/// `scipy.linalg.dft(n, scale)`: the matrix of the discrete Fourier transform.
///
/// # Errors
/// Never in practice.
pub fn dft(n: usize, scale: DftScale) -> Result<NdArray<Complex<f64>>> {
    // omegas[i] ** j by NumPy's complex power for an integer exponent (`npy_cpow`): the roots are `exp(-2 pi i k / n)`, and
    // the power is 1 for the exponent 0, the number itself for 1, a product for 2 and 3, and square-and-multiply below 100
    let omega = |k: usize| {
        let a = -2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
        Complex::new(a.cos(), a.sin())
    };
    let one = Complex::new(1.0, 0.0);
    let power = |a: Complex<f64>, e: usize| -> Complex<f64> {
        match e {
            0 => one,
            1 => a,
            2 => a * a,
            3 => a * (a * a),
            _ if e < 100 => {
                let (mut acc, mut p, mut mask) = (one, a, 1_usize);
                loop {
                    if e & mask != 0 {
                        acc *= p;
                    }
                    mask <<= 1;
                    if e < mask {
                        break;
                    }
                    p *= p;
                }
                acc
            }
            _ => {
                let (r, theta) = (a.re.hypot(a.im), a.im.atan2(a.re));
                let (mag, angle) = (r.powi(e as i32), theta * e as f64);
                Complex::new(mag * angle.cos(), mag * angle.sin())
            }
        }
    };
    let mut data = Vec::with_capacity(n * n);
    for i in 0..n {
        let w = omega(i);
        for j in 0..n {
            data.push(power(w, j));
        }
    }
    // dividing a complex array by a real scalar: NumPy makes the scalar complex and divides by Smith's algorithm, which for
    // a zero imaginary part multiplies by the reciprocal
    let divide = |data: &mut Vec<Complex<f64>>, d: f64| {
        let scl = 1.0 / (d + 0.0 * 0.0);
        for z in data.iter_mut() {
            *z = Complex::new((z.re + z.im * 0.0) * scl, (z.im - z.re * 0.0) * scl);
        }
    };
    match scale {
        DftScale::None => {}
        DftScale::SqrtN => divide(&mut data, (n as f64).sqrt()),
        DftScale::N => divide(&mut data, n as f64),
    }
    matrix(data, n, n)
}

/// `scipy.linalg.fiedler(a)`: the symmetric matrix of the absolute differences `|a[i] - a[j]|`.
///
/// # Errors
/// `ValueError` for an input of more than one dimension.
pub fn fiedler(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let a = flat(a)?;
    let n = a.len();
    let mut data = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            data.push((a[i] - a[j]).abs());
        }
    }
    matrix(data, n, n)
}

/// `scipy.linalg.fiedler_companion(a)`: the Fiedler companion matrix of the polynomial with coefficients `a`.
///
/// # Errors
/// `ValueError` if the leading coefficient is zero.
pub fn fiedler_companion(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let a = flat(a)?;
    if a.len() <= 2 {
        return match a.len() {
            2 => matrix(vec![-(a[1] / a[0])], 1, 1),
            1 => matrix(Vec::new(), 0, 0),
            _ => NdArray::from_vec(Vec::new(), &[0]),
        };
    }
    if a[0] == 0.0 {
        return value_error("Leading coefficient is zero.");
    }
    let a: Vec<f64> = a.iter().map(|&v| v / a[0]).collect();
    let n = a.len() - 1;
    let mut c = vec![0.0; n * n];
    let mut put = |r: usize, col: usize, v: f64| c[r * n + col] = v;
    // c[range(3, n, 2), range(1, n-2, 2)] = 1
    for (r, col) in (3..n).step_by(2).zip((1..n.saturating_sub(2)).step_by(2)) {
        put(r, col, 1.0);
    }
    // c[range(2, n, 2), range(1, n-1, 2)] = -a[3::2]
    for ((r, col), v) in (2..n)
        .step_by(2)
        .zip((1..n - 1).step_by(2))
        .zip(a.iter().skip(3).step_by(2))
    {
        put(r, col, -v);
    }
    // c[range(0, n-2, 2), range(2, n, 2)] = 1
    for (r, col) in (0..n.saturating_sub(2)).step_by(2).zip((2..n).step_by(2)) {
        put(r, col, 1.0);
    }
    // c[range(0, n-1, 2), range(1, n, 2)] = -a[2::2]
    for ((r, col), v) in (0..n - 1)
        .step_by(2)
        .zip((1..n).step_by(2))
        .zip(a.iter().skip(2).step_by(2))
    {
        put(r, col, -v);
    }
    put(0, 0, -a[1]);
    put(1, 0, 1.0);
    matrix(c, n, n)
}

/// The `mode` of `convolution_matrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvolutionMode {
    /// `'full'`.
    Full,
    /// `'valid'`.
    Valid,
    /// `'same'`.
    Same,
}

impl ConvolutionMode {
    /// Parses SciPy's `mode` argument.
    ///
    /// # Errors
    /// `ValueError` for anything but `"full"`, `"valid"` and `"same"`.
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "full" => Ok(Self::Full),
            "valid" => Ok(Self::Valid),
            "same" => Ok(Self::Same),
            _ => value_error("'mode' argument must be one of ('full', 'valid', 'same')"),
        }
    }
}

/// `scipy.linalg.convolution_matrix(a, n, mode)`: the matrix `A` with `A @ v` the convolution of `a` and `v` (`v` of length
/// `n`), in the given `mode`.
///
/// # Errors
/// `ValueError` if `n` is zero or `a` is empty.
pub fn convolution_matrix<T: Clone + num_core::Zero + Conjugate>(
    a: &NdArray<T>,
    n: usize,
    mode: ConvolutionMode,
) -> Result<NdArray<T>> {
    if n == 0 {
        return value_error("n must be a positive integer.");
    }
    let a = flat(a)?;
    let m = a.len();
    if m == 0 {
        return value_error("len(a) must be at least 1.");
    }
    let mut az = a.clone();
    az.extend(std::iter::repeat_n(T::zero(), n - 1));
    let mut raz: Vec<T> = a.iter().rev().cloned().collect();
    raz.extend(std::iter::repeat_n(T::zero(), n - 1));
    let (col0, row0): (Vec<T>, Vec<T>) = match mode {
        ConvolutionMode::Full => (az, raz[raz.len() - n..].to_vec()),
        ConvolutionMode::Same | ConvolutionMode::Valid => {
            let (tb, te) = if mode == ConvolutionMode::Same {
                let trim = n.min(m) - 1;
                (trim / 2, trim - trim / 2)
            } else {
                let t = n.min(m) - 1;
                (t, t)
            };
            (
                az[tb..az.len() - te].to_vec(),
                raz[raz.len() - n - tb..raz.len() - tb].to_vec(),
            )
        }
    };
    let (c, r) = (
        NdArray::from_vec(col0.clone(), &[col0.len()])?,
        NdArray::from_vec(row0.clone(), &[row0.len()])?,
    );
    toeplitz(&c, Some(&r))
}
