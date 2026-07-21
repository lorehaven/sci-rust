//! Overflow-safe accumulation of a sum of squares.
//!
//! Shared by `nrm2` and `lassq`, which are the same algorithm with different
//! endings: `nrm2` reduces the accumulator to `scale * sqrt(sumsq)` and
//! returns it, while `lassq` hands back the `(scale, sumsq)` pair so a caller
//! can keep accumulating across several calls.
//!
//! The idea is to bin each element by magnitude. Squaring a value near the top
//! of the range overflows and one near the bottom underflows to zero, so
//! elements above `tbig` are scaled down by `sbig` before squaring, elements
//! below `tsml` are scaled up by `ssml`, and the rest are squared directly.
//! Only the bins that were used contribute to the result, and the scale factor
//! is undone at the end.

use fortran_array::prelude::*;

/// Magnitude thresholds and scale factors for one precision.
///
/// The reference computes these at compile time from `radix`, `minexponent`,
/// `maxexponent` and `digits` (in `LA_CONSTANTS` for `lassq`, inline for
/// `nrm2` -- the values agree). Those expressions evaluate to exact powers of
/// two, reproduced here as the exponents they work out to:
///
/// | | `f32` | `f64` |
/// |---|---|---|
/// | `tsml` | `2^-63` | `2^-511` |
/// | `tbig` | `2^52` | `2^486` |
/// | `ssml` | `2^75` | `2^537` |
/// | `sbig` | `2^-76` | `2^-538` |
pub trait SumSqScale: RealScalar {
    /// Below this an element is "small" and is scaled up before squaring.
    fn tsml() -> Self;
    /// Above this an element is "large" and is scaled down before squaring.
    fn tbig() -> Self;
    /// Scale-up factor applied to small elements.
    fn ssml() -> Self;
    /// Scale-down factor applied to large elements.
    fn sbig() -> Self;
}

impl SumSqScale for f32 {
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

impl SumSqScale for f64 {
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

/// The three magnitude bins.
pub struct SumSquares<T: SumSqScale> {
    asml: T,
    amed: T,
    abig: T,
    /// Cleared once any large element is seen. Small elements stop being
    /// accumulated at that point: they cannot affect a total dominated by
    /// something astronomically bigger, and adding them would only cost time.
    notbig: bool,
}

impl<T: SumSqScale> SumSquares<T> {
    /// An empty accumulator.
    pub fn new() -> Self {
        Self {
            asml: T::zero(),
            amed: T::zero(),
            abig: T::zero(),
            notbig: true,
        }
    }

    /// Whether no large element has been seen yet.
    pub const fn notbig(&self) -> bool {
        self.notbig
    }

    /// Folds one already-absolute value into the right bin.
    pub fn push(&mut self, ax: T) {
        if ax > T::tbig() {
            let scaled = ax * T::sbig();
            self.abig += scaled * scaled;
            self.notbig = false;
        } else if ax < T::tsml() {
            if self.notbig {
                let scaled = ax * T::ssml();
                self.asml += scaled * scaled;
            }
        } else {
            self.amed += ax * ax;
        }
    }

    /// Adds a pre-scaled quantity straight into the large bin.
    ///
    /// Used by `lassq` to fold an incoming `(scale, sumsq)` pair in.
    pub fn add_big(&mut self, v: T) {
        self.abig += v;
    }

    /// Adds a pre-scaled quantity straight into the small bin.
    pub fn add_small(&mut self, v: T) {
        self.asml += v;
    }

    /// Adds a quantity straight into the medium bin.
    pub fn add_medium(&mut self, v: T) {
        self.amed += v;
    }

    /// Reduces the bins to a `(scale, sumsq)` pair whose product-of-squares
    /// is the accumulated total: the true sum of squares is
    /// `scale^2 * sumsq`.
    pub fn finish(self) -> (T, T) {
        let (zero, one) = (T::zero(), T::one());
        let (mut asml, mut amed, mut abig) = (self.asml, self.amed, self.abig);

        // The reference writes this as `amed > 0 .or. LA_ISNAN(amed)` (and
        // nrm2 adds a redundant `amed > maxN`). The NaN arm matters: a NaN
        // compares false against zero, so without it a NaN in the medium bin
        // would be silently dropped.
        let amed_contributes = amed > zero || amed.is_nan();

        if abig > zero {
            if amed_contributes {
                abig += (amed * T::sbig()) * T::sbig();
            }
            (one / T::sbig(), abig)
        } else if asml > zero {
            if amed_contributes {
                // Both bins carry weight: combine them via the larger one so
                // the ratio stays representable.
                amed = amed.sqrt();
                asml = asml.sqrt() / T::ssml();
                let (ymin, ymax) = if asml > amed {
                    (amed, asml)
                } else {
                    (asml, amed)
                };
                let r = ymin / ymax;
                (one, ymax * ymax * (one + r * r))
            } else {
                (one / T::ssml(), asml)
            }
        } else {
            (one, amed)
        }
    }
}
