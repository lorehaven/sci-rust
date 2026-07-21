//! Generates a plane rotation that eliminates one component.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lartg` generates the cosine `c` and sine `s` of a Givens plane rotation so
//! that
//!
//! ```text
//! [  c  s ] [ f ]   [ r ]
//! [ -s  c ] [ g ] = [ 0 ]
//! ```
//!
//! with `c >= 0` and `c**2 + s**2 = 1`. It is the *generator* — the companion
//! of [`crate::blas::rot`], which *applies* a rotation. Compared with the older
//! BLAS `srotg`, this version guarantees a non-negative `c`, returns the full
//! `r`, and is written to avoid overflow and underflow via the safe-range
//! constants `safmin`/`safmax`.
//!
//! Only the real precisions [`slartg`]/[`dlartg`] are provided here; the complex
//! `clartg`/`zlartg` follow a substantially different algorithm and are handled
//! separately.
//!
//! # Arguments
//! - `f`: The first component of the vector to be rotated.
//! - `g`: The second component, which the rotation drives to zero.
//! - `c`: On exit, the cosine of the rotation (always `>= 0`).
//! - `s`: On exit, the sine of the rotation.
//! - `r`: On exit, the non-zero component of the rotated vector.
//!
//! # Note
//! The three special cases (`g == 0`, `f == 0`, and both components safely in
//! range) are handled without rescaling; the general branch divides through by
//! a safe scale `u` first. This function is part of the LAPACK library.

/// Real Single Precision implementation of lartg
pub fn slartg(f: f32, g: f32, c: &mut f32, s: &mut f32, r: &mut f32) {
    lartg(f, g, c, s, r);
}

/// Real Double Precision implementation of lartg
pub fn dlartg(f: f64, g: f64, c: &mut f64, s: &mut f64, r: &mut f64) {
    lartg(f, g, c, s, r);
}

fn lartg<T: num::traits::Float>(f: T, g: T, c: &mut T, s: &mut T, r: &mut T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    // `safmin` is the smallest positive normal number (LA_CONSTANTS `ssafmin`),
    // and `safmax` its reciprocal — the same values the reference derives from
    // `radix**minexponent`.
    let safmin = T::min_positive_value();
    let safmax = one / safmin;
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / two).sqrt();

    let f1 = f.abs();
    let g1 = g.abs();

    if g == zero {
        *c = one;
        *s = zero;
        *r = f;
    } else if f == zero {
        *c = zero;
        // sign(1, g): magnitude one carrying g's sign.
        *s = one.copysign(g);
        *r = g1;
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        *c = f1 / d;
        // sign(d, f): d is non-negative, so this is d carrying f's sign.
        *r = d.copysign(f);
        *s = g / *r;
    } else {
        // Rescale by a safe factor before squaring so `f*f + g*g` cannot
        // overflow or underflow.
        let u = safmin.max(f1).max(g1).min(safmax);
        let fs = f / u;
        let gs = g / u;
        let d = (fs * fs + gs * gs).sqrt();
        *c = fs.abs() / d;
        *r = d.copysign(f);
        *s = gs / *r;
        *r = *r * u;
    }
}
