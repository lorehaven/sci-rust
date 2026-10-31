//! Extra-precision matrix-vector products: the `BLAS_*_X` kernels XBLAS provides.
//!
//! # [Original] Online Documentation
//! - [XBLAS](https://www.netlib.org/xblas/)
//!
//! # Purpose
//! The `*rfsx` / `*svxx` drivers compute their residuals `y := alpha*op(A)*x +
//! beta*y` in roughly twice the working precision, which LAPACK delegates to
//! the separate XBLAS library. These are the entries it calls, for general
//! (`gemv_x`), general band (`gbmv_x`), symmetric (`symv_x`) and Hermitian
//! (`hemv_x`) matrices, each also with the `x` supplied as an unevaluated sum
//! `head + tail` (the `*2_x` forms). Every kernel works for `f32`, `f64`,
//! `Complex<f32>` and `Complex<f64>`.
//!
//! # Method
//! Products and sums are accumulated in double-double arithmetic (a pair of
//! `f64` carrying about 106 bits) and rounded to the working precision once at
//! the end, so the result is the correctly rounded value up to the rare case
//! where the exact answer lies within ~2^-100 of a rounding boundary. The
//! reference XBLAS selects its algorithm from a precision argument; only
//! `blas_prec_extra`, the one LAPACK uses, is provided, hence no such argument.
//!
//! # Arguments
//! Same order as XBLAS with the precision argument dropped; matrices are
//! column-major, strides `incx`/`incy` must be positive, and the Hermitian
//! kernels ignore the imaginary part of the diagonal.
//!
//! # Errors
//! Negative dimensions, a too-small leading dimension or a non-positive stride.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::suboptimal_flops
)]

use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::{Trans, Uplo};

/// Unevaluated sum of two `f64`s (about 106 significant bits).
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

impl Dd {
    const ZERO: Self = Self(0.0, 0.0);

    fn add(self, o: Self) -> Self {
        let (s, e) = two_sum(self.0, o.0);
        let (t, f) = two_sum(self.1, o.1);
        let (s, e) = quick_two_sum(s, e + t);
        let (s, e) = quick_two_sum(s, e + f);
        Self(s, e)
    }

    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }

    fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    fn mul(self, o: Self) -> Self {
        let (p, e) = two_prod(self.0, o.0);
        let (s, e) = quick_two_sum(p, e + (self.0 * o.1 + self.1 * o.0));
        Self(s, e)
    }
}

/// Double-double complex number.
#[derive(Clone, Copy, Debug)]
pub struct Cd(Dd, Dd);

impl Cd {
    const ZERO: Self = Self(Dd::ZERO, Dd::ZERO);

    fn add(self, o: Self) -> Self {
        Self(self.0.add(o.0), self.1.add(o.1))
    }

    fn mul(self, o: Self) -> Self {
        Self(
            self.0.mul(o.0).sub(self.1.mul(o.1)),
            self.0.mul(o.1).add(self.1.mul(o.0)),
        )
    }

    fn conj(self) -> Self {
        Self(self.0, self.1.neg())
    }

    const fn real_only(self) -> Self {
        Self(self.0, Dd::ZERO)
    }
}

/// Element types the extra-precision kernels accept.
pub trait Xs: Copy {
    /// Whether the type is complex (so `conj` is meaningful).
    const COMPLEX: bool;
    /// Exact widening to double-double complex.
    fn to_cd(self) -> Cd;
    /// Rounds a double-double complex back to the working precision.
    fn from_cd(c: Cd) -> Self;
}

impl Xs for f32 {
    const COMPLEX: bool = false;
    fn to_cd(self) -> Cd {
        Cd(Dd(f64::from(self), 0.0), Dd::ZERO)
    }
    fn from_cd(c: Cd) -> Self {
        (c.0.0 + c.0.1) as Self
    }
}

impl Xs for f64 {
    const COMPLEX: bool = false;
    fn to_cd(self) -> Cd {
        Cd(Dd(self, 0.0), Dd::ZERO)
    }
    fn from_cd(c: Cd) -> Self {
        c.0.0 + c.0.1
    }
}

impl Xs for Complex<f32> {
    const COMPLEX: bool = true;
    fn to_cd(self) -> Cd {
        Cd(Dd(f64::from(self.re), 0.0), Dd(f64::from(self.im), 0.0))
    }
    fn from_cd(c: Cd) -> Self {
        Self::new((c.0.0 + c.0.1) as f32, (c.1.0 + c.1.1) as f32)
    }
}

impl Xs for Complex<f64> {
    const COMPLEX: bool = true;
    fn to_cd(self) -> Cd {
        Cd(Dd(self.re, 0.0), Dd(self.im, 0.0))
    }
    fn from_cd(c: Cd) -> Self {
        Self::new(c.0.0 + c.0.1, c.1.0 + c.1.1)
    }
}

const fn check_inc(pos: i32, inc: i32) -> Result<()> {
    if inc <= 0 {
        return Err(LapackError::invalid_argument(
            pos,
            "stride must be positive",
        ));
    }
    Ok(())
}

/// Shared core: `y(i) := alpha * sum_k elem(i, k) * (xh(k) + xt(k)) + beta*y(i)`.
fn product<T: Xs>(
    nout: usize,
    nsum: usize,
    elem: impl Fn(usize, usize) -> Option<Cd>,
    x: &[T],
    tail: Option<&[T]>,
    incx: usize,
    alpha: T,
    beta: T,
    y: &mut [T],
    incy: usize,
) {
    let (alpha, beta) = (alpha.to_cd(), beta.to_cd());
    for i in 0..nout {
        let mut s = Cd::ZERO;
        for k in 0..nsum {
            if let Some(a) = elem(i, k) {
                let mut xv = x[k * incx].to_cd();
                if let Some(t) = tail {
                    xv = xv.add(t[k * incx].to_cd());
                }
                s = s.add(a.mul(xv));
            }
        }
        let yi = &mut y[i * incy];
        *yi = T::from_cd(alpha.mul(s).add(beta.mul(yi.to_cd())));
    }
}

macro_rules! gemv_like {
    ($(#[$doc:meta])* $name:ident, $($tl:ident)?) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name<T: Xs>(
            trans: Trans, m: i32, n: i32, alpha: T, a: &[T], lda: i32,
            x: &[T], $($tl: &[T],)? incx: i32, beta: T, y: &mut [T], incy: i32,
        ) -> Result<()> {
            if m < 0 {
                return Err(LapackError::invalid_argument(2, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if lda < m.max(1) {
                return Err(LapackError::invalid_argument(6, "LDA must be at least max(1, M)"));
            }
            check_inc(8, incx)?;
            check_inc(11, incy)?;
            let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
            let at = |i: usize, j: usize| a[i + j * ld].to_cd();
            let tail: Option<&[T]> = None$(.or(Some($tl)))?;
            if trans == Trans::NoTranspose {
                product(mu, nu, |i, k| Some(at(i, k)), x, tail, incx as usize, alpha, beta, y, incy as usize);
            } else {
                let conj = trans == Trans::ConjugateTranspose && T::COMPLEX;
                product(nu, mu, |i, k| Some(if conj { at(k, i).conj() } else { at(k, i) }),
                    x, tail, incx as usize, alpha, beta, y, incy as usize);
            }
            Ok(())
        }
    };
}

gemv_like!(
    /// `y := alpha*op(A)*x + beta*y` in extra precision (`BLAS_xGEMV_X`).
    gemv_x,
);
gemv_like!(
    /// As [`gemv_x`] with `x = head + tail` (`BLAS_xGEMV2_X`).
    gemv2_x,
    tail
);

macro_rules! gbmv_like {
    ($(#[$doc:meta])* $name:ident, $($tl:ident)?) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name<T: Xs>(
            trans: Trans, m: i32, n: i32, kl: i32, ku: i32, alpha: T, a: &[T], lda: i32,
            x: &[T], $($tl: &[T],)? incx: i32, beta: T, y: &mut [T], incy: i32,
        ) -> Result<()> {
            if m < 0 {
                return Err(LapackError::invalid_argument(2, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if kl < 0 {
                return Err(LapackError::invalid_argument(4, "KL must be non-negative"));
            } else if ku < 0 {
                return Err(LapackError::invalid_argument(5, "KU must be non-negative"));
            } else if lda < kl + ku + 1 {
                return Err(LapackError::invalid_argument(8, "LDA must be at least KL + KU + 1"));
            }
            check_inc(10, incx)?;
            check_inc(13, incy)?;
            let (mu, nu, ld, kl, ku) = (m as usize, n as usize, lda as usize, kl as usize, ku as usize);
            // A(r, c) lives at AB(ku + r - c, c) (0-based), inside the band only.
            let at = |r: usize, c: usize| {
                (r <= c + kl && c <= r + ku).then(|| a[ku + r - c + c * ld].to_cd())
            };
            let tail: Option<&[T]> = None$(.or(Some($tl)))?;
            if trans == Trans::NoTranspose {
                product(mu, nu, at, x, tail, incx as usize, alpha, beta, y, incy as usize);
            } else {
                let conj = trans == Trans::ConjugateTranspose && T::COMPLEX;
                product(nu, mu, |i, k| at(k, i).map(|v| if conj { v.conj() } else { v }),
                    x, tail, incx as usize, alpha, beta, y, incy as usize);
            }
            Ok(())
        }
    };
}

gbmv_like!(
    /// Band `y := alpha*op(A)*x + beta*y` in extra precision (`BLAS_xGBMV_X`).
    gbmv_x,
);
gbmv_like!(
    /// As [`gbmv_x`] with `x = head + tail` (`BLAS_xGBMV2_X`).
    gbmv2_x,
    tail
);

macro_rules! symv_like {
    ($(#[$doc:meta])* $name:ident, $herm:expr, $($tl:ident)?) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name<T: Xs>(
            uplo: Uplo, n: i32, alpha: T, a: &[T], lda: i32,
            x: &[T], $($tl: &[T],)? incx: i32, beta: T, y: &mut [T], incy: i32,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < n.max(1) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            check_inc(7, incx)?;
            check_inc(10, incy)?;
            let (nu, ld) = (n as usize, lda as usize);
            let upper = uplo == Uplo::Upper;
            let herm: bool = $herm && T::COMPLEX;
            let at = |i: usize, k: usize| {
                if i == k {
                    let d = a[i + i * ld].to_cd();
                    Some(if herm { d.real_only() } else { d })
                } else if (upper && k > i) || (!upper && k < i) {
                    Some(a[i + k * ld].to_cd())
                } else {
                    let v = a[k + i * ld].to_cd();
                    Some(if herm { v.conj() } else { v })
                }
            };
            let tail: Option<&[T]> = None$(.or(Some($tl)))?;
            product(nu, nu, at, x, tail, incx as usize, alpha, beta, y, incy as usize);
            Ok(())
        }
    };
}

symv_like!(
    /// Symmetric `y := alpha*A*x + beta*y` in extra precision (`BLAS_xSYMV_X`).
    symv_x,
    false,
);
symv_like!(
    /// As [`symv_x`] with `x = head + tail` (`BLAS_xSYMV2_X`).
    symv2_x,
    false,
    tail
);
symv_like!(
    /// Hermitian `y := alpha*A*x + beta*y` in extra precision (`BLAS_xHEMV_X`).
    hemv_x,
    true,
);
symv_like!(
    /// As [`hemv_x`] with `x = head + tail` (`BLAS_xHEMV2_X`).
    hemv2_x,
    true,
    tail
);

/// Maps the BLAST transpose constants (`111`, `112`, `113`) LAPACK passes around.
pub(crate) const fn blas_trans_(t: i32) -> Trans {
    match t {
        111 => Trans::NoTranspose,
        112 => Trans::Transpose,
        _ => Trans::ConjugateTranspose,
    }
}

/// Maps the BLAST triangle constants (`121` upper, `122` lower).
pub(crate) const fn blas_uplo_(u: i32) -> Uplo {
    if u == 121 { Uplo::Upper } else { Uplo::Lower }
}
