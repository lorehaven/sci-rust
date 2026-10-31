//! Generates a plane rotation whose rotated component is nonnegative.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lartgp` generates a plane rotation so that
//!
//! ```text
//! [  cs  sn ]   [ f ]   [ r ]
//! [ -sn  cs ] . [ g ] = [ 0 ]   with cs**2 + sn**2 = 1.
//! ```
//!
//! It is a slower, more accurate version of the Level-1 BLAS `rotg`, differing
//! in that `f` and `g` are unchanged on return, `g = 0` gives `cs = ±1, sn = 0`,
//! `f = 0` (and `g != 0`) gives `cs = 0, sn = ±1`, and the sign is chosen so
//! that `r >= 0`. It is the sign-controlled companion of the faster
//! [`crate::lartg`].
//!
//! # Arguments
//! - `f`: The first component of the vector to be rotated.
//! - `g`: The second component of the vector to be rotated.
//! - `cs`: On exit, the cosine of the rotation.
//! - `sn`: On exit, the sine of the rotation.
//! - `r`: On exit, the nonzero component of the rotated vector (`>= 0`).
//!
//! # Note
//! Machine parameters are recomputed on each entry (the reference comments out
//! its `SAVE`d values for thread safety); this port does the same. This function
//! is part of the LAPACK library.
use crate::helpers::GfMaxMin;

/// Real Single Precision implementation of lartgp
pub fn slartgp(f: f32, g: f32, cs: &mut f32, sn: &mut f32, r: &mut f32) {
    let (c, s, rr) = lartgp(f, g);
    *cs = c;
    *sn = s;
    *r = rr;
}

/// Real Double Precision implementation of lartgp
pub fn dlartgp(f: f64, g: f64, cs: &mut f64, sn: &mut f64, r: &mut f64) {
    let (c, s, rr) = lartgp(f, g);
    *cs = c;
    *sn = s;
    *r = rr;
}

/// Returns `(cs, sn, r)`, the rotation and the rotated component.
///
/// Shared by [`slartgp`]/[`dlartgp`] and reused by [`crate::lartgs`].
#[allow(clippy::suboptimal_flops)]
pub(crate) fn lartgp<T: num_core::traits::Float>(f: T, g: T) -> (T, T, T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;

    // Machine parameters, matching the reference's per-entry recomputation.
    // SAFMIN = SLAMCH('S'): in IEEE arithmetic the smallest positive normal.
    let safmin = T::min_positive_value();
    // EPS = SLAMCH('E'): the rounding unit, half the machine epsilon.
    let eps = T::epsilon() / two;
    // SAFMN2 = base ** INT( log(safmin/eps) / log(base) / 2 ), base = 2. The
    // scale factor is a power of two, so scaling and its inverse are exact.
    let k = ((safmin / eps).ln() / two.ln() / two)
        .trunc()
        .to_i32()
        .unwrap_or(0);
    let safmn2 = two.powi(k);
    let safmx2 = one / safmn2;

    if g == zero {
        // sign(1, f): magnitude one carrying f's sign.
        (one.copysign(f), zero, f.abs())
    } else if f == zero {
        (zero, one.copysign(g), g.abs())
    } else {
        let mut f1 = f;
        let mut g1 = g;
        let mut scale = f1.abs().gmax(g1.abs());
        let (mut cs, mut sn, mut r);
        if scale >= safmx2 {
            // Rescale down (capped at 20 steps) before squaring.
            let mut count = 0;
            loop {
                count += 1;
                f1 = f1 * safmn2;
                g1 = g1 * safmn2;
                scale = f1.abs().gmax(g1.abs());
                if !(scale >= safmx2 && count < 20) {
                    break;
                }
            }
            r = (f1 * f1 + g1 * g1).sqrt();
            cs = f1 / r;
            sn = g1 / r;
            for _ in 0..count {
                r = r * safmx2;
            }
        } else if scale <= safmn2 {
            // Rescale up before squaring.
            let mut count = 0;
            loop {
                count += 1;
                f1 = f1 * safmx2;
                g1 = g1 * safmx2;
                scale = f1.abs().gmax(g1.abs());
                if scale > safmn2 {
                    break;
                }
            }
            r = (f1 * f1 + g1 * g1).sqrt();
            cs = f1 / r;
            sn = g1 / r;
            for _ in 0..count {
                r = r * safmn2;
            }
        } else {
            r = (f1 * f1 + g1 * g1).sqrt();
            cs = f1 / r;
            sn = g1 / r;
        }
        // r is a square root and thus already nonnegative; the reference keeps
        // this sign correction, which therefore never fires.
        if r < zero {
            cs = -cs;
            sn = -sn;
            r = -r;
        }
        (cs, sn, r)
    }
}
