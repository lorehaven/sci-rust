//! `scipy.linalg`'s matrix equations: Sylvester, continuous and discrete Lyapunov.

use lapack_rs::options::Trans;
use num_rs::linalg::matmul;
use num_rs::ndarray::NdArray;

use super::basic::{AssumeA, inv, solve};
use super::glue::{
    dim, dims, finite, from_fortran, from_lapack, lin_alg, square, to_fortran, value_error,
};
use super::matfuncs::schur;
use crate::Result;

fn mm(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<NdArray<f64>> {
    matmul(a, b)
}

/// `X` with `R X + X S^T = F` (`tranb` transposes `S`), by `trsyl`, scaled back.
fn trsyl(
    r: &NdArray<f64>,
    s: &NdArray<f64>,
    f: &NdArray<f64>,
    tranb: Trans,
) -> Result<NdArray<f64>> {
    let (m, n) = dims(f)?;
    let (fr, fs) = (to_fortran(r)?, to_fortran(s)?);
    let mut ff = to_fortran(f)?;
    let mut scale = 1.0;
    let info = lapack_rs::trsyl::dtrsyl(
        Trans::NoTranspose,
        tranb,
        1,
        dim(m),
        dim(n),
        &fr,
        dim(m),
        &fs,
        dim(n),
        &mut ff,
        dim(m),
        &mut scale,
    )
    .map_err(|e| from_lapack(&e))?;
    if info < 0 {
        return Err(value_error(format!(
            "?TRSYL exited with the internal error \"illegal value in argument number {}.\"",
            -info
        )));
    }
    let y = from_fortran(&ff, m, m, n)?;
    Ok(y.map(|&v| v * scale))
}

fn t(a: &NdArray<f64>) -> NdArray<f64> {
    a.t().copy()
}

/// `scipy.linalg.solve_sylvester(a, b, q)`: `X` with `a X + X b = q`.
///
/// # Errors
/// `ValueError` for shapes that do not fit, infinities or NaNs; `LinAlgError` if a Schur form does not converge.
pub fn solve_sylvester(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    q: &NdArray<f64>,
) -> Result<NdArray<f64>> {
    let (n, m) = (square(a)?, square(b)?);
    finite(a)?;
    finite(b)?;
    finite(q)?;
    if q.shape() != [n, m] {
        return Err(value_error("shapes of a, b and q do not fit"));
    }
    if n == 0 || m == 0 {
        return NdArray::from_vec(Vec::new(), &[n, m]);
    }
    let (r, u) = schur(a)?;
    let (s, v) = schur(&t(b))?;
    let f = mm(&mm(&t(&u), q)?, &v)?;
    let y = trsyl(&r, &s, &f, Trans::Transpose)?;
    mm(&mm(&u, &y)?, &t(&v))
}

/// `scipy.linalg.solve_continuous_lyapunov(a, q)`: `X` with `a X + X a^H = q`.
///
/// # Errors
/// `ValueError` for matrices that are not square and of one shape, infinities or NaNs; `LinAlgError` if the Schur form does
/// not converge.
pub fn solve_continuous_lyapunov(a: &NdArray<f64>, q: &NdArray<f64>) -> Result<NdArray<f64>> {
    let n = square(a).map_err(|_| value_error("Matrix a should be square."))?;
    square(q).map_err(|_| value_error("Matrix q should be square."))?;
    finite(a)?;
    finite(q)?;
    if a.shape() != q.shape() {
        return Err(value_error("Matrix a and q should have the same shape."));
    }
    if n == 0 {
        return Ok(a.copy());
    }
    let (r, u) = schur(a)?;
    let f = mm(&t(&u), &mm(q, &u)?)?;
    let y = trsyl(&r, &r, &f, Trans::Transpose)?;
    mm(&mm(&u, &y)?, &t(&u))
}

/// The method of `solve_discrete_lyapunov`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LyapunovMethod {
    /// Chosen by the size: `Direct` below 10, `Bilinear` from 10.
    Auto,
    /// The Kronecker form, a linear system of order `n^2`.
    Direct,
    /// A bilinear transformation to the continuous equation.
    Bilinear,
}

impl LyapunovMethod {
    /// Parses SciPy's `method` (`"direct"`, `"bilinear"`, any case).
    ///
    /// # Errors
    /// `ValueError` for another name.
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_lowercase().as_str() {
            "direct" => Ok(Self::Direct),
            "bilinear" => Ok(Self::Bilinear),
            _ => Err(value_error(format!("Unknown solver {name}"))),
        }
    }
}

/// `scipy.linalg.solve_discrete_lyapunov(a, q, method)`: `X` with `a X a^H - X + q = 0`.
///
/// # Errors
/// `ValueError` for shapes that do not fit; `LinAlgError` for a singular system.
pub fn solve_discrete_lyapunov(
    a: &NdArray<f64>,
    q: &NdArray<f64>,
    method: LyapunovMethod,
) -> Result<NdArray<f64>> {
    let n = square(a)?;
    finite(a)?;
    finite(q)?;
    let method = match method {
        LyapunovMethod::Auto if n >= 10 => LyapunovMethod::Bilinear,
        LyapunovMethod::Auto => LyapunovMethod::Direct,
        other => other,
    };
    match method {
        LyapunovMethod::Direct => {
            let ad = a.to_vec();
            let nn = n * n;
            // lhs = I - kron(a, a)
            let mut lhs = vec![0.0; nn * nn];
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        for l in 0..n {
                            lhs[(i * n + k) * nn + (j * n + l)] = -(ad[i * n + j] * ad[k * n + l]);
                        }
                    }
                }
            }
            for p in 0..nn {
                lhs[p * nn + p] += 1.0;
            }
            let rhs = NdArray::from_vec(q.to_vec(), &[nn])?;
            let x = solve(
                &NdArray::from_vec(lhs, &[nn, nn])?,
                &rhs,
                AssumeA::General,
                false,
                false,
            )?;
            x.reshape(&[
                isize::try_from(n).unwrap_or(0),
                isize::try_from(n).unwrap_or(0),
            ])
        }
        _ => {
            let eye = num_rs::eye::<f64>(n, None, 0);
            let ah = t(a);
            let plus = ah.zip_with(&eye, |&x, &y| x + y)?;
            let minus = ah.zip_with(&eye, |&x, &y| x - y)?;
            let ahi_inv = inv(&plus)?;
            let b = mm(&minus, &ahi_inv)?;
            let ai = a.zip_with(&eye, |&x, &y| x + y)?;
            let c = mm(&mm(&inv(&ai)?, q)?, &ahi_inv)?.map(|&v| 2.0 * v);
            solve_continuous_lyapunov(&t(&b), &c.map(|&v| -v))
        }
    }
    .map_err(|e| {
        if e.kind() == crate::ErrorKind::LinAlg {
            lin_alg(e.message().to_string())
        } else {
            e
        }
    })
}
