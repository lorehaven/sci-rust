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
//! with `c >= 0` and `c**2 + |s|**2 = 1`. It is the *generator* — the companion
//! of [`crate::blas::rot`], which *applies* a rotation. Compared with the older
//! BLAS `srotg`, this version guarantees a non-negative `c`, returns the full
//! `r`, and is written to avoid overflow and underflow via the safe-range
//! constants `safmin`/`safmax`.
//!
//! All four precisions are provided: the real [`slartg`]/[`dlartg`] and the
//! complex [`clartg`]/[`zlartg`]. In the complex forms `c` stays real while
//! `f`, `g`, `r` and `s` are complex, and the algorithm is substantially more
//! involved — it scales `f` and `g` independently and works with the squared
//! magnitudes `|f|**2`, `|g|**2` and their sum to keep every intermediate
//! inside the safe range.
//!
//! # Arguments
//! - `f`: The first component of the vector to be rotated.
//! - `g`: The second component, which the rotation drives to zero.
//! - `c`: On exit, the cosine of the rotation (always `>= 0`, and real).
//! - `s`: On exit, the sine of the rotation.
//! - `r`: On exit, the non-zero component of the rotated vector.
//!
//! # Note
//! The real special cases (`g == 0`, `f == 0`, and both components safely in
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

pub(crate) fn lartg<T: num_core::traits::Float>(f: T, g: T, c: &mut T, s: &mut T, r: &mut T) {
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

use crate::helpers::GfMaxMin;
use num_core::complex::Complex;

/// Complex Single Precision implementation of lartg
pub fn clartg(
    f: Complex<f32>,
    g: Complex<f32>,
    c: &mut f32,
    s: &mut Complex<f32>,
    r: &mut Complex<f32>,
) {
    clartg_generic(f, g, c, s, r);
}

/// Complex Double Precision implementation of lartg
pub fn zlartg(
    f: Complex<f64>,
    g: Complex<f64>,
    c: &mut f64,
    s: &mut Complex<f64>,
    r: &mut Complex<f64>,
) {
    clartg_generic(f, g, c, s, r);
}

/// The shared inner computation of the complex generator, reached once `f2`
/// (`|f|**2` of the working, possibly scaled, `f`), `h2` (`|f|**2 + |g|**2`) and
/// the working operands `fnum`/`gnum` are known. Returns `(c, r, s)` before any
/// final rescaling.
///
/// The complex multiplies and divides here are all either complex-by-real
/// (which gfortran computes component-wise, matching `num-complex`) or
/// complex-by-complex on finite, magnitude-normalised operands (where the naive
/// formula matches libgcc's `__mulsc3`). Separate operations are kept unfused,
/// hence the `suboptimal_flops` allowance.
#[allow(clippy::suboptimal_flops)]
fn givens_core<T: num_core::traits::Float>(
    fnum: Complex<T>,
    gnum: Complex<T>,
    f2: T,
    h2: T,
    safmin: T,
    rtmin: T,
    rtmax: T,
    two: T,
) -> (T, Complex<T>, Complex<T>) {
    if f2 >= h2 * safmin {
        // safmin <= f2/h2 <= 1, and h2/f2 is finite.
        let c = (f2 / h2).sqrt();
        let r = fnum / c;
        let rtmax = rtmax * two;
        let s = if f2 > rtmin && h2 < rtmax {
            (fnum / f2.sqrt()) * (gnum.conj() / h2.sqrt())
        } else {
            gnum.conj() * (r / h2)
        };
        (c, r, s)
    } else {
        // f2/h2 may be subnormal and h2/f2 may overflow, so factor through
        // d = sqrt(f2*h2) instead.
        let d = (f2 * h2).sqrt();
        let c = f2 / d;
        let r = if c >= safmin {
            fnum / c
        } else {
            // COMPLEX*REAL as gfortran evaluates it: a full multiply, so a
            // signed zero in a component is handled the same way (see the note
            // on the final rescaling below).
            fnum * Complex::new(h2 / d, T::zero())
        };
        let s = (fnum / f2.sqrt()) * (gnum.conj() / h2.sqrt());
        (c, r, s)
    }
}

#[allow(clippy::suboptimal_flops)]
fn clartg_generic<T: num_core::traits::Float>(
    f: Complex<T>,
    g: Complex<T>,
    c: &mut T,
    s: &mut Complex<T>,
    r: &mut Complex<T>,
) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let four = two + two;
    let safmin = T::min_positive_value();
    let safmax = one / safmin;
    let rtmin = safmin.sqrt();
    let czero = Complex::new(zero, zero);
    // |t|**2, kept as two squares plus an add (never a hypot) to match the
    // reference's ABSSQ exactly.
    let abssq = |t: Complex<T>| t.re * t.re + t.im * t.im;

    if g == czero {
        *c = one;
        *s = czero;
        *r = f;
    } else if f == czero {
        *c = zero;
        if g.re == zero {
            // Purely imaginary g: the magnitude is |Im(g)|, no squaring needed.
            let rval = g.im.abs();
            *r = Complex::new(rval, zero);
            *s = g.conj() / rval;
        } else if g.im == zero {
            let rval = g.re.abs();
            *r = Complex::new(rval, zero);
            *s = g.conj() / rval;
        } else {
            let g1 = g.re.abs().gmax(g.im.abs());
            let rtmax = (safmax / two).sqrt();
            if g1 > rtmin && g1 < rtmax {
                let d = abssq(g).sqrt();
                *s = g.conj() / d;
                *r = Complex::new(d, zero);
            } else {
                let u = safmin.max(g1).min(safmax);
                let gs = g / u;
                let d = abssq(gs).sqrt();
                *s = gs.conj() / d;
                *r = Complex::new(d * u, zero);
            }
        }
    } else {
        let f1 = f.re.abs().gmax(f.im.abs());
        let g1 = g.re.abs().gmax(g.im.abs());
        let rtmax = (safmax / four).sqrt();
        if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
            // Both components in range: no rescaling.
            let f2 = abssq(f);
            let h2 = f2 + abssq(g);
            let (cc, rr, ss) = givens_core(f, g, f2, h2, safmin, rtmin, rtmax, two);
            *c = cc;
            *r = rr;
            *s = ss;
        } else {
            // Rescale f and g (independently, if their magnitudes differ
            // wildly) before squaring.
            let u = safmin.max(f1).max(g1).min(safmax);
            let gs = g / u;
            let g2 = abssq(gs);
            let (w, fs, f2, h2) = if f1 / u < rtmin {
                let v = safmin.max(f1).min(safmax);
                let w = v / u;
                let fs = f / v;
                let f2 = abssq(fs);
                (w, fs, f2, f2 * (w * w) + g2)
            } else {
                let fs = f / u;
                let f2 = abssq(fs);
                (one, fs, f2, f2 + g2)
            };
            let (cc, rr, ss) = givens_core(fs, gs, f2, h2, safmin, rtmin, rtmax, two);
            // Undo the scaling on c and r only; s is a unit-modulus ratio.
            // `r * u` is COMPLEX*REAL, which gfortran does as a full multiply
            // (`r.re*u`, `r.re*0 + r.im*u`); going through `Complex::new(u, 0)`
            // reproduces that, so a signed zero in a component matches.
            *c = cc * w;
            *r = rr * Complex::new(u, zero);
            *s = ss;
        }
    }
}
