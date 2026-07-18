//! Euclidean norm of a vector, computed without spurious overflow.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `nrm2` returns
//!
//! ```text
//! sqrt( sum( |x(i)|^2 ) )
//! ```
//!
//! computed so that the result is accurate even when the naive sum of squares
//! would overflow or underflow. A vector containing `1e30` has a perfectly
//! representable norm in single precision, but `1e30 * 1e30` is infinity.
//!
//! # Arguments
//! - `n`: The number of elements in the vector `x`.
//! - `x`: The vector `x`.
//! - `incx`: The stride between successive elements of `x`. May be negative.
//!
//! # Note
//! This is the modern (LAPACK 3.10+) three-accumulator formulation, not the
//! older single running-scale loop. Elements are binned by magnitude into
//! small, medium and large accumulators, each scaled so its squares stay in
//! range, and only the bins that were used contribute to the result.
//!
//! This function is part of the BLAS library.

use fortran_array::prelude::*;
use num::traits::Float;

use super::start_index;

/// Magnitude thresholds and scale factors for one precision.
///
/// The reference computes these at compile time from `radix`, `minexponent`,
/// `maxexponent` and `digits`. Those expressions evaluate to exact powers of
/// two, reproduced here as the exponents they work out to:
///
/// | | `f32` | `f64` |
/// |---|---|---|
/// | `tsml` | `2^-63` | `2^-511` |
/// | `tbig` | `2^52` | `2^486` |
/// | `ssml` | `2^75` | `2^537` |
/// | `sbig` | `2^-76` | `2^-538` |
trait Nrm2Real: Float {
    /// Below this an element is "small" and is scaled up before squaring.
    fn tsml() -> Self;
    /// Above this an element is "large" and is scaled down before squaring.
    fn tbig() -> Self;
    /// Scale-up factor applied to small elements.
    fn ssml() -> Self;
    /// Scale-down factor applied to large elements.
    fn sbig() -> Self;
}

impl Nrm2Real for f32 {
    fn tsml() -> Self {
        Self::powi(2.0, -63)
    }
    fn tbig() -> Self {
        Self::powi(2.0, 52)
    }
    fn ssml() -> Self {
        Self::powi(2.0, 75)
    }
    fn sbig() -> Self {
        Self::powi(2.0, -76)
    }
}

impl Nrm2Real for f64 {
    fn tsml() -> Self {
        Self::powi(2.0, -511)
    }
    fn tbig() -> Self {
        Self::powi(2.0, 486)
    }
    fn ssml() -> Self {
        Self::powi(2.0, 537)
    }
    fn sbig() -> Self {
        Self::powi(2.0, -538)
    }
}

/// The three magnitude bins, accumulated separately.
struct Bins<T: Nrm2Real> {
    asml: T,
    amed: T,
    abig: T,
    /// Cleared once any large element is seen. Small elements stop being
    /// accumulated at that point: they cannot affect a norm dominated by
    /// something `2^128` times bigger, and adding them would only cost time.
    notbig: bool,
}

impl<T: Nrm2Real> Bins<T> {
    fn new() -> Self {
        Self {
            asml: T::zero(),
            amed: T::zero(),
            abig: T::zero(),
            notbig: true,
        }
    }

    /// Folds one already-absolute component into the right bin.
    fn push(&mut self, ax: T) {
        if ax > T::tbig() {
            let scaled = ax * T::sbig();
            self.abig = self.abig + scaled * scaled;
            self.notbig = false;
        } else if ax < T::tsml() {
            if self.notbig {
                let scaled = ax * T::ssml();
                self.asml = self.asml + scaled * scaled;
            }
        } else {
            self.amed = self.amed + ax * ax;
        }
    }

    /// Combines the bins into `scale * sqrt(sum of squares)`.
    fn finish(self) -> T {
        let (zero, one) = (T::zero(), T::one());
        let (mut asml, mut amed, mut abig) = (self.asml, self.amed, self.abig);

        // The reference writes this as `amed > 0 .or. amed > maxN .or.
        // amed /= amed`. The last two look redundant next to the first, but
        // they are how it keeps a NaN in the medium bin from being dropped --
        // a NaN compares false against zero. Spelled with is_nan() here.
        let max_n = T::max_value();
        let amed_contributes = amed > zero || amed > max_n || amed.is_nan();

        let (scl, sumsq) = if abig > zero {
            if amed_contributes {
                abig = abig + (amed * T::sbig()) * T::sbig();
            }
            (one / T::sbig(), abig)
        } else if asml > zero {
            if amed_contributes {
                // Both bins carry weight: combine them via the larger one so
                // the ratio stays representable.
                amed = amed.sqrt();
                asml = asml.sqrt() / T::ssml();
                let (ymin, ymax) = if asml > amed { (amed, asml) } else { (asml, amed) };
                let r = ymin / ymax;
                (one, ymax * ymax * (one + r * r))
            } else {
                (one / T::ssml(), asml)
            }
        } else {
            (one, amed)
        };

        scl * sumsq.sqrt()
    }
}

/// Real Single Precision implementation of nrm2
#[must_use]
pub fn snrm2(n: i32, x: &FortranArray<f32>, incx: i32) -> f32 {
    nrm2_real(n, x, incx)
}

/// Real Double Precision implementation of nrm2
#[must_use]
pub fn dnrm2(n: i32, x: &FortranArray<f64>, incx: i32) -> f64 {
    nrm2_real(n, x, incx)
}

/// Euclidean norm of a Complex Single Precision vector, returned as a real
///
/// Each element contributes its real and imaginary parts as two separate
/// terms, exactly as the reference does.
#[must_use]
pub fn scnrm2(n: i32, x: &FortranArray<num::complex::Complex<f32>>, incx: i32) -> f32 {
    nrm2_complex(n, x, incx)
}

/// Euclidean norm of a Complex Double Precision vector, returned as a real
///
/// See [`scnrm2`].
#[must_use]
pub fn dznrm2(n: i32, x: &FortranArray<num::complex::Complex<f64>>, incx: i32) -> f64 {
    nrm2_complex(n, x, incx)
}

fn nrm2_real<T>(n: i32, x: &FortranArray<T>, incx: i32) -> T
where
    T: Number + Nrm2Real,
{
    if n <= 0 {
        return T::zero();
    }
    let mut bins = Bins::new();
    let mut ix = start_index(n, incx);
    for _ in 1..=n {
        bins.push(x[ix].abs());
        ix += incx;
    }
    bins.finish()
}

fn nrm2_complex<T>(n: i32, x: &FortranArray<num::complex::Complex<T>>, incx: i32) -> T
where
    T: Number + Nrm2Real,
    num::complex::Complex<T>: Number,
{
    if n <= 0 {
        return T::zero();
    }
    let mut bins = Bins::new();
    let mut ix = start_index(n, incx);
    for _ in 1..=n {
        let z = x[ix];
        // Real part first, then imaginary: the bins are order-sensitive
        // because floating point addition is not associative.
        bins.push(z.re.abs());
        bins.push(z.im.abs());
        ix += incx;
    }
    bins.finish()
}
