//! The `numpy.poly1d` family: polynomials as arrays of coefficients, highest power first.
//!
//! `poly`, `roots`, `polyadd`, `polysub`, `polymul`, `polydiv`, `polyder`, `polyint`, `polyval`, `polyfit` and the
//! [`Poly1d`] class. (The `numpy.polynomial` classes are in [`crate::polynomial`].)

use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

use num_core::Complex;

use crate::error::{NumError, Result};
use crate::linalg;
use crate::math::RealOrComplex;
use crate::ndarray::NdArray;

type C = Complex<f64>;

fn complex_convolve(a: &[C], b: &[C]) -> Vec<C> {
    let mut out = vec![Complex { re: 0.0, im: 0.0 }; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let p = Complex {
                re: x.re * y.re - x.im * y.im,
                im: x.re * y.im + x.im * y.re,
            };
            out[i + j] = Complex {
                re: out[i + j].re + p.re,
                im: out[i + j].im + p.im,
            };
        }
    }
    out
}

/// The coefficients of the monic polynomial with these (complex) roots; real if the roots come in conjugate pairs.
#[must_use]
pub fn poly_complex(seq_of_zeros: &NdArray<C>) -> RealOrComplex {
    let roots = seq_of_zeros.to_vec();
    let mut a = vec![Complex { re: 1.0, im: 0.0 }];
    for r in &roots {
        a = complex_convolve(
            &a,
            &[
                Complex { re: 1.0, im: 0.0 },
                Complex {
                    re: -r.re,
                    im: -r.im,
                },
            ],
        );
    }
    let key = |z: &C| (z.re, z.im);
    let cmp =
        |x: &(f64, f64), y: &(f64, f64)| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal);
    let mut sorted: Vec<(f64, f64)> = roots.iter().map(key).collect();
    sorted.sort_by(cmp);
    let mut conjugates: Vec<(f64, f64)> = roots.iter().map(|z| (z.re, -z.im)).collect();
    conjugates.sort_by(cmp);
    if sorted == conjugates {
        RealOrComplex::Real(NdArray::from_values(a.iter().map(|z| z.re).collect()))
    } else {
        RealOrComplex::Complex(NdArray::from_values(a))
    }
}

/// `numpy.poly(seq_of_zeros)`: the coefficients of the monic polynomial with these roots; for a square matrix, its
/// characteristic polynomial.
///
/// # Errors
/// `ValueError` unless the input is a vector or a non-empty square matrix.
pub fn poly(seq_of_zeros: &NdArray<f64>) -> Result<RealOrComplex> {
    let seq = if seq_of_zeros.ndim() == 0 {
        seq_of_zeros.reshape(&[1])?
    } else {
        seq_of_zeros.view()
    };
    match seq.shape() {
        [n, m] if n == m && *n != 0 => Ok(poly_complex(&linalg::eigvals(&seq)?)),
        [_] => {
            let mut a = vec![1.0];
            for r in seq.to_vec() {
                let mut next = vec![0.0; a.len() + 1];
                for (i, &x) in a.iter().enumerate() {
                    next[i] += x;
                    next[i + 1] += x * -r;
                }
                a = next;
            }
            Ok(RealOrComplex::Real(NdArray::from_values(a)))
        }
        _ => Err(NumError::value(
            "input must be 1d or non-empty square 2d array.",
        )),
    }
}

/// `numpy.roots(p)`: the roots of the polynomial with coefficients `p`, from the eigenvalues of its companion matrix; real
/// if every root is.
///
/// # Errors
/// `ValueError` unless `p` is a vector.
pub fn roots(p: &NdArray<f64>) -> Result<RealOrComplex> {
    let p = if p.ndim() == 0 {
        p.reshape(&[1])?
    } else {
        p.view()
    };
    if p.ndim() != 1 {
        return Err(NumError::value("Input must be a rank-1 array."));
    }
    let v = p.to_vec();
    let (Some(first), Some(last)) = (
        v.iter().position(|&x| x != 0.0),
        v.iter().rposition(|&x| x != 0.0),
    ) else {
        return Ok(RealOrComplex::Real(NdArray::from_values(Vec::new())));
    };
    let trailing_zeros = v.len() - last - 1;
    let core = &v[first..=last];
    let n = core.len();
    let mut values: Vec<C> = Vec::new();
    if n > 1 {
        let companion = NdArray::from_fn(&[n - 1, n - 1], |ix| {
            if ix[0] == 0 {
                -core[ix[1] + 1] / core[0]
            } else if ix[0] == ix[1] + 1 {
                1.0
            } else {
                0.0
            }
        });
        values = linalg::eigvals(&companion)?.to_vec();
    }
    let all_real = values.iter().all(|z| z.im == 0.0);
    values.extend(std::iter::repeat_n(
        Complex { re: 0.0, im: 0.0 },
        trailing_zeros,
    ));
    Ok(if all_real {
        RealOrComplex::Real(NdArray::from_values(values.iter().map(|z| z.re).collect()))
    } else {
        RealOrComplex::Complex(NdArray::from_values(values))
    })
}

fn pad_front(v: &[f64], len: usize) -> Vec<f64> {
    let mut out = vec![0.0; len - v.len()];
    out.extend_from_slice(v);
    out
}

fn as_vec(a: &NdArray<f64>) -> Vec<f64> {
    if a.ndim() == 0 {
        a.to_vec()
    } else {
        a.ravel().to_vec()
    }
}

/// `numpy.polyadd(a1, a2)`.
#[must_use]
pub fn polyadd(a1: &NdArray<f64>, a2: &NdArray<f64>) -> NdArray<f64> {
    let (x, y) = (as_vec(a1), as_vec(a2));
    let n = x.len().max(y.len());
    let (x, y) = (pad_front(&x, n), pad_front(&y, n));
    NdArray::from_values(x.iter().zip(&y).map(|(a, b)| a + b).collect())
}

/// `numpy.polysub(a1, a2)`.
#[must_use]
pub fn polysub(a1: &NdArray<f64>, a2: &NdArray<f64>) -> NdArray<f64> {
    let (x, y) = (as_vec(a1), as_vec(a2));
    let n = x.len().max(y.len());
    let (x, y) = (pad_front(&x, n), pad_front(&y, n));
    NdArray::from_values(x.iter().zip(&y).map(|(a, b)| a - b).collect())
}

/// `numpy.polymul(a1, a2)`.
#[must_use]
pub fn polymul(a1: &NdArray<f64>, a2: &NdArray<f64>) -> NdArray<f64> {
    let (x, y) = (as_vec(a1), as_vec(a2));
    if x.is_empty() || y.is_empty() {
        return NdArray::from_values(Vec::new());
    }
    let mut out = vec![0.0; x.len() + y.len() - 1];
    for (i, &a) in x.iter().enumerate() {
        for (j, &b) in y.iter().enumerate() {
            out[i + j] += a * b;
        }
    }
    NdArray::from_values(out)
}

/// `numpy.polydiv(u, v)`: the quotient and remainder of polynomial division.
#[must_use]
pub fn polydiv(u: &NdArray<f64>, v: &NdArray<f64>) -> (NdArray<f64>, NdArray<f64>) {
    let (u, v) = (as_vec(u), as_vec(v));
    let (m, n) = (u.len() - 1, v.len() - 1);
    let scale = 1.0 / v[0];
    let mut q = vec![0.0; (m + 1).saturating_sub(n).max(1)];
    let mut r = u;
    for k in 0..(m + 1).saturating_sub(n) {
        let d = scale * r[k];
        q[k] = d;
        for (j, &vj) in v.iter().enumerate() {
            r[k + j] -= d * vj;
        }
    }
    // numpy trims leading remainder terms with `allclose(r[0], 0, rtol=1e-14)`, whose default atol is 1e-8
    while r.len() > 1 && r[0].abs() <= 1e-8 {
        r.remove(0);
    }
    (NdArray::from_values(q), NdArray::from_values(r))
}

/// `numpy.polyder(p, m)`: the `m`-th derivative.
///
/// # Errors
/// Never in practice (`m` cannot be negative here).
pub fn polyder(p: &NdArray<f64>, m: usize) -> Result<NdArray<f64>> {
    let mut v = as_vec(p);
    for _ in 0..m {
        let n = v.len().saturating_sub(1);
        v = (0..n).map(|i| v[i] * (n - i) as f64).collect();
    }
    Ok(NdArray::from_values(v))
}

/// `numpy.polyint(p, m, k)`: the `m`-fold integral with these integration constants (zeros if none; one constant is used
/// for all).
///
/// # Errors
/// `ValueError` if `k` has more than one constant but fewer than `m`.
pub fn polyint(p: &NdArray<f64>, m: usize, k: Option<&[f64]>) -> Result<NdArray<f64>> {
    let constants: Vec<f64> = match k {
        None => vec![0.0; m],
        Some(k) if k.len() == 1 && m > 1 => vec![k[0]; m],
        Some(k) => k.to_vec(),
    };
    if constants.len() < m {
        return Err(NumError::value(
            "k must be a scalar or a rank-1 array of length 1 or >m.",
        ));
    }
    let mut v = as_vec(p);
    for constant in constants.iter().take(m) {
        let n = v.len();
        let mut next: Vec<f64> = (0..n).map(|i| v[i] / (n - i) as f64).collect();
        next.push(*constant);
        v = next;
    }
    Ok(NdArray::from_values(v))
}

/// `numpy.polyval(p, x)`: the polynomial at each element of `x`, by Horner's rule.
#[must_use]
pub fn polyval(p: &NdArray<f64>, x: &NdArray<f64>) -> NdArray<f64> {
    let coefficients = as_vec(p);
    x.map(|&xv| coefficients.iter().fold(0.0, |y, &pv| y * xv + pv))
}

/// What [`polyfit`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct PolyFit {
    /// The coefficients, highest power first.
    pub coefficients: NdArray<f64>,
    /// The sum of squared residuals (empty unless the fit is overdetermined and of full rank).
    pub residuals: NdArray<f64>,
    /// The rank of the scaled Vandermonde matrix.
    pub rank: usize,
    /// Its singular values.
    pub singular_values: NdArray<f64>,
    /// The cutoff used.
    pub rcond: f64,
    /// The covariance matrix of the coefficients, if asked for.
    pub covariance: Option<NdArray<f64>>,
}

/// `numpy.polyfit(x, y, deg, rcond, w, cov)`: the least-squares polynomial of degree `deg` through the points. `cov`:
/// `None` for no covariance, `Some(false)` scaled by the residuals, `Some(true)` unscaled.
///
/// # Errors
/// `ValueError` for `deg < 0`, mismatched lengths, an empty `x`, or too few points for `cov`.
pub fn polyfit(
    x: &NdArray<f64>,
    y: &NdArray<f64>,
    deg: usize,
    rcond: Option<f64>,
    w: Option<&NdArray<f64>>,
    cov: Option<bool>,
) -> Result<PolyFit> {
    let order = deg + 1;
    if x.ndim() != 1 || x.is_empty() {
        return Err(NumError::new(
            crate::error::ErrorKind::Type,
            "expected non-empty 1D vector for x",
        ));
    }
    if y.ndim() < 1 || y.ndim() > 2 || x.shape()[0] != y.shape()[0] {
        return Err(NumError::new(
            crate::error::ErrorKind::Type,
            "expected x and y to have same length",
        ));
    }
    let n = x.shape()[0];
    let rcond = rcond.unwrap_or(n as f64 * f64::EPSILON);
    let xs = x.to_vec();
    // the Vandermonde matrix row by row, each power from the one before (as NumPy's `vander` does)
    let mut lhs = vec![0.0_f64; n * order];
    for (row, &xv) in lhs.chunks_exact_mut(order).zip(&xs) {
        row[order - 1] = 1.0;
        for j in (0..order - 1).rev() {
            row[j] = row[j + 1] * xv;
        }
    }
    let mut rhs = y.copy();
    if let Some(w) = w {
        if w.ndim() != 1 || w.shape()[0] != n {
            return Err(NumError::new(
                crate::error::ErrorKind::Type,
                "expected w and y to have the same length",
            ));
        }
        let wv = w.to_vec();
        for (row, &wi) in lhs.chunks_exact_mut(order).zip(&wv) {
            row.iter_mut().for_each(|v| *v *= wi);
        }
        rhs = if rhs.ndim() == 2 {
            NdArray::from_fn(rhs.shape(), |ix| {
                rhs.get(&[ix[0] as isize, ix[1] as isize]).unwrap_or(0.0) * wv[ix[0]]
            })
        } else {
            NdArray::from_fn(rhs.shape(), |ix| {
                rhs.get(&[ix[0] as isize]).unwrap_or(0.0) * wv[ix[0]]
            })
        };
    }
    let mut sums = vec![0.0_f64; order];
    for row in lhs.chunks_exact(order) {
        for (acc, &v) in sums.iter_mut().zip(row) {
            *acc += v * v;
        }
    }
    let scale: Vec<f64> = sums.iter().map(|s| s.sqrt()).collect();
    for row in lhs.chunks_exact_mut(order) {
        for (v, &sc) in row.iter_mut().zip(&scale) {
            *v /= sc;
        }
    }
    let scaled = NdArray::from_vec(lhs, &[n, order])?;
    let fit = linalg::lstsq(&scaled, &rhs, Some(rcond))?;
    let coefficients = if fit.solution.ndim() == 1 {
        NdArray::from_fn(&[order], |ix| {
            fit.solution.get(&[ix[0] as isize]).unwrap_or(0.0) / scale[ix[0]]
        })
    } else {
        NdArray::from_fn(fit.solution.shape(), |ix| {
            fit.solution
                .get(&[ix[0] as isize, ix[1] as isize])
                .unwrap_or(0.0)
                / scale[ix[0]]
        })
    };
    let covariance = match cov {
        None => None,
        Some(unscaled) => {
            let gram = crate::matmul(&scaled.t(), &scaled)?;
            let base = linalg::inv(&gram)?;
            let base = NdArray::from_fn(&[order, order], |ix| {
                base.get(&[ix[0] as isize, ix[1] as isize]).unwrap_or(0.0)
                    / (scale[ix[0]] * scale[ix[1]])
            });
            let fac = if unscaled {
                1.0
            } else {
                if n <= order {
                    return Err(NumError::value(
                        "the number of data points must exceed order to scale the covariance matrix",
                    ));
                }
                fit.residuals.to_vec().first().copied().unwrap_or(f64::NAN) / (n - order) as f64
            };
            Some(base.map(|&v| v * fac))
        }
    };
    Ok(PolyFit {
        coefficients,
        residuals: fit.residuals,
        rank: fit.rank,
        singular_values: fit.singular_values,
        rcond,
        covariance,
    })
}

/// `numpy.poly1d`: a polynomial as an object, with arithmetic, evaluation, derivative and integral.
#[derive(Clone, Debug, PartialEq)]
pub struct Poly1d {
    coeffs: Vec<f64>,
    variable: String,
}

impl Poly1d {
    /// `poly1d(c)`: leading zeros are dropped (the zero polynomial is `[0.0]`).
    #[must_use]
    pub fn new(coefficients: &[f64]) -> Self {
        let start = coefficients
            .iter()
            .position(|&c| c != 0.0)
            .unwrap_or(coefficients.len());
        let coeffs = if start == coefficients.len() {
            vec![0.0]
        } else {
            coefficients[start..].to_vec()
        };
        Self {
            coeffs,
            variable: "x".to_string(),
        }
    }

    /// `poly1d(r, True)`: the monic polynomial with these roots.
    ///
    /// # Errors
    /// `ValueError` for roots that are not a vector.
    pub fn from_roots(roots: &NdArray<f64>) -> Result<Self> {
        match poly(roots)? {
            RealOrComplex::Real(c) => Ok(Self::new(&c.to_vec())),
            RealOrComplex::Complex(_) => {
                Err(NumError::value("complex coefficients are not supported"))
            }
        }
    }

    /// The same polynomial written in another variable (`poly1d(c, variable='t')`).
    #[must_use]
    pub fn with_variable(mut self, variable: &str) -> Self {
        self.variable = variable.to_string();
        self
    }

    /// `p.coeffs` (`c`, `coef`, `coefficients`).
    #[must_use]
    pub fn coeffs(&self) -> NdArray<f64> {
        NdArray::from_values(self.coeffs.clone())
    }

    /// `p.variable`.
    #[must_use]
    pub fn variable(&self) -> &str {
        &self.variable
    }

    /// `p.order` (`o`): the degree.
    #[must_use]
    pub fn order(&self) -> usize {
        self.coeffs.len() - 1
    }

    /// `p.roots` (`r`).
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalue iteration does not converge.
    pub fn roots(&self) -> Result<RealOrComplex> {
        roots(&self.coeffs())
    }

    /// `p(x)`.
    #[must_use]
    pub fn call(&self, x: &NdArray<f64>) -> NdArray<f64> {
        polyval(&self.coeffs(), x)
    }

    /// `p[k]`: the coefficient of `x**k` (zero beyond the degree).
    #[must_use]
    pub fn get(&self, power: usize) -> f64 {
        if power > self.order() {
            0.0
        } else {
            self.coeffs[self.order() - power]
        }
    }

    /// `p[k] = value`: sets the coefficient of `x**k`, growing the polynomial if needed.
    pub fn set(&mut self, power: usize, value: f64) {
        if power > self.order() {
            let mut grown = vec![0.0; power - self.order()];
            grown.append(&mut self.coeffs);
            self.coeffs = grown;
        }
        let i = self.order() - power;
        self.coeffs[i] = value;
    }

    /// `p.deriv(m)`.
    #[must_use]
    pub fn deriv(&self, m: usize) -> Self {
        let d = polyder(&self.coeffs(), m).map_or_else(|_| vec![0.0], |a| a.to_vec());
        Self::new(&d)
    }

    /// `p.integ(m, k)`.
    ///
    /// # Errors
    /// `ValueError` for too few constants.
    pub fn integ(&self, m: usize, k: Option<&[f64]>) -> Result<Self> {
        Ok(Self::new(&polyint(&self.coeffs(), m, k)?.to_vec()))
    }

    /// `p ** n`.
    #[must_use]
    pub fn pow(&self, n: u32) -> Self {
        let mut result = vec![1.0];
        for _ in 0..n {
            result = polymul(
                &NdArray::from_values(self.coeffs.clone()),
                &NdArray::from_values(result),
            )
            .to_vec();
        }
        Self::new(&result)
    }

    /// `p / q` for polynomials: quotient and remainder.
    #[must_use]
    pub fn div_rem(&self, other: &Self) -> (Self, Self) {
        let (q, r) = polydiv(&self.coeffs(), &other.coeffs());
        (Self::new(&q.to_vec()), Self::new(&r.to_vec()))
    }

    /// `p * scalar`.
    #[must_use]
    pub fn scale(&self, factor: f64) -> Self {
        Self::new(&self.coeffs.iter().map(|c| c * factor).collect::<Vec<_>>())
    }
}

impl Add for &Poly1d {
    type Output = Poly1d;

    fn add(self, rhs: &Poly1d) -> Poly1d {
        Poly1d::new(&polyadd(&self.coeffs(), &rhs.coeffs()).to_vec())
    }
}

impl Sub for &Poly1d {
    type Output = Poly1d;

    fn sub(self, rhs: &Poly1d) -> Poly1d {
        Poly1d::new(&polysub(&self.coeffs(), &rhs.coeffs()).to_vec())
    }
}

impl Mul for &Poly1d {
    type Output = Poly1d;

    fn mul(self, rhs: &Poly1d) -> Poly1d {
        Poly1d::new(&polymul(&self.coeffs(), &rhs.coeffs()).to_vec())
    }
}

impl Neg for &Poly1d {
    type Output = Poly1d;

    fn neg(self) -> Poly1d {
        Poly1d::new(&self.coeffs.iter().map(|c| -c).collect::<Vec<_>>())
    }
}

/// Python's `f"{x:.4g}"`.
fn format_g4(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".to_string()
        } else if x > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    let sci = format!("{x:.3e}");
    let exponent: i32 = sci
        .split_once('e')
        .and_then(|(_, e)| e.parse().ok())
        .unwrap_or(0);
    if (-4..4).contains(&exponent) {
        let decimals = usize::try_from(3 - exponent).unwrap_or(0);
        let fixed = format!("{x:.decimals$}");
        if fixed.contains('.') {
            fixed
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            fixed
        }
    } else {
        let (mantissa, _) = sci.split_once('e').unwrap_or((&sci, "0"));
        let mantissa = if mantissa.contains('.') {
            mantissa.trim_end_matches('0').trim_end_matches('.')
        } else {
            mantissa
        };
        format!(
            "{mantissa}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    }
}

/// NumPy's `_raise_power`: puts the exponents of `x**2` on a line above.
fn raise_power(text: &str) -> String {
    let wrap = 70;
    let bytes: Vec<char> = text.chars().collect();
    let (mut n, mut line1, mut line2) = (0_usize, String::new(), String::new());
    let mut output = String::from(" ");
    while let Some(found) =
        (n..bytes.len().saturating_sub(1)).find(|&i| bytes[i] == '*' && bytes[i + 1] == '*')
    {
        let mut end = found + 2;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        let power: String = bytes[found + 2..end].iter().collect();
        let part: String = bytes[n..found].iter().collect();
        n = end;
        let add2 = format!("{part}{}", " ".repeat(power.len().saturating_sub(1)));
        let add1 = format!(
            "{}{power}",
            " ".repeat(part.chars().count().saturating_sub(1))
        );
        if line2.len() + add2.len() > wrap || line1.len() + add1.len() > wrap {
            output += &format!("{line1}\n{line2}\n ");
            line1 = add1;
            line2 = add2;
        } else {
            line2 += &part;
            line2 += &" ".repeat(power.len().saturating_sub(1));
            line1 += &" ".repeat(part.chars().count().saturating_sub(1));
            line1 += &power;
        }
    }
    let rest: String = bytes[n..].iter().collect();
    format!("{output}{line1}\n{line2}{rest}")
}

impl fmt::Display for Poly1d {
    /// `str(p)`: the polynomial in two lines, powers above, as NumPy prints it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let var = &self.variable;
        let first_nonzero = self
            .coeffs
            .iter()
            .position(|&c| c != 0.0)
            .unwrap_or(self.coeffs.len());
        let coeffs = &self.coeffs[first_nonzero.min(self.coeffs.len())..];
        let n = coeffs.len().saturating_sub(1);
        let mut text = "0".to_string();
        for (k, &coeff) in coeffs.iter().enumerate() {
            let coef = format_g4(coeff);
            let power = n - k;
            let piece = match power {
                0 if coef != "0" => coef.clone(),
                0 if k == 0 => "0".to_string(),
                0 => String::new(),
                1 if coef == "0" => String::new(),
                1 => format!("{coef} {var}"),
                _ if coef == "0" => String::new(),
                _ => format!("{coef} {var}**{power}"),
            };
            if k > 0 {
                if !piece.is_empty() {
                    text = match piece.strip_prefix('-') {
                        Some(positive) => format!("{text} - {positive}"),
                        None => format!("{text} + {piece}"),
                    };
                }
            } else {
                text = piece;
            }
        }
        f.write_str(&raise_power(&text))
    }
}
