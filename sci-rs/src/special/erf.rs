//! The error function and its relatives: `erf`, `erfc`, `erfcx`, `erfi`, `erfinv`, `erfcinv`, `dawsn`, `fresnel`, and the normal
//! distribution's `ndtr`, `log_ndtr`, `ndtri`.
//!
//! The error function is summed from a series of positive terms for small arguments and from Laplace's continued fraction for
//! large ones; the inverses are Newton or Halley iterations on those.

/// `erfcx(x) = e^{x^2} erfc(x)`.
#[must_use]
pub fn erfcx(x: f64) -> f64 {
    super::faddeeva::erfcx(x)
}

/// `erf(x)`: the error function.
#[must_use]
pub fn erf(x: f64) -> f64 {
    super::cephes::erf(x)
}

/// `erfc(x) = 1 - erf(x)`, without the cancellation for large `x`.
#[must_use]
pub fn erfc(x: f64) -> f64 {
    super::cephes::erfc(x)
}

/// `dawsn(x)`: Dawson's integral `e^{-x^2} int_0^x e^{t^2} dt`.
#[must_use]
pub fn dawsn(x: f64) -> f64 {
    super::faddeeva::dawsn(x)
}

/// `erfi(x) = -i erf(i x)`: the imaginary error function.
#[must_use]
pub fn erfi(x: f64) -> f64 {
    super::faddeeva::erfi(x)
}

/// `erfinv(y)`: the inverse of `erf`, on `(-1, 1)`; `+-inf` at `+-1`, NaN outside.
#[must_use]
pub fn erfinv(y: f64) -> f64 {
    super::cephes::erfinv(y)
}

/// `erfcinv(y)`: the inverse of `erfc`, on `(0, 2)`; `inf` at 0, `-inf` at 2, NaN outside.
#[must_use]
pub fn erfcinv(y: f64) -> f64 {
    super::cephes::erfcinv(y)
}

/// `ndtr(x)`: the standard normal distribution function.
#[must_use]
pub fn ndtr(x: f64) -> f64 {
    super::cephes::ndtr(x)
}

/// `log_ndtr(x)`: the logarithm of the standard normal distribution function, accurate in the far tails.
#[must_use]
pub fn log_ndtr(x: f64) -> f64 {
    super::cephes::log_ndtr(x)
}

/// `ndtri(p)`: the inverse of `ndtr`, the standard normal quantile.
#[must_use]
pub fn ndtri(p: f64) -> f64 {
    super::cephes::ndtri(p)
}

/// `fresnel(x)`: the Fresnel integrals `(S(x), C(x))`.
#[must_use]
pub fn fresnel(x: f64) -> (f64, f64) {
    super::cephes::fresnl(x)
}
