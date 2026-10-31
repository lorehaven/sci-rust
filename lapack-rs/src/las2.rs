//! Singular values of a real 2-by-2 triangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `las2` computes the two singular values of the 2-by-2 upper triangular
//! matrix
//!
//! ```text
//! [ f  g ]
//! [ 0  h ]
//! ```
//!
//! returning `ssmin` (the smaller singular value) and `ssmax` (the larger). It
//! is the singular-value-only companion of `lasv2`, which also produces the
//! left and right rotations.
//!
//! # Arguments
//! - `f`: The `(1, 1)` element.
//! - `g`: The `(1, 2)` element.
//! - `h`: The `(2, 2)` element.
//! - `ssmin`: On exit, the smaller singular value.
//! - `ssmax`: On exit, the larger singular value.
//!
//! # Note
//! The algorithm is arranged so that no intermediate overflows or underflows
//! for representable inputs, and `ssmin` is computed accurately even when it is
//! tiny relative to `ssmax`. This function is part of the LAPACK library.

/// Real Single Precision implementation of las2
pub fn slas2(f: f32, g: f32, h: f32, ssmin: &mut f32, ssmax: &mut f32) {
    let (mn, mx) = las2(f, g, h);
    *ssmin = mn;
    *ssmax = mx;
}

/// Real Double Precision implementation of las2
pub fn dlas2(f: f64, g: f64, h: f64, ssmin: &mut f64, ssmax: &mut f64) {
    let (mn, mx) = las2(f, g, h);
    *ssmin = mn;
    *ssmax = mx;
}

/// Returns `(ssmin, ssmax)`, the smaller and larger singular values.
fn las2<T: num_core::traits::Float>(f: T, g: T, h: T) -> (T, T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;

    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let fhmn = crate::helpers::gmin(fa, ha);
    let fhmx = crate::helpers::gmax(fa, ha);

    if fhmn == zero {
        let ssmin = zero;
        let ssmax = if fhmx == zero {
            ga
        } else {
            let mx = crate::helpers::gmax(fhmx, ga);
            let mn = crate::helpers::gmin(fhmx, ga);
            let q = mn / mx;
            mx * (one + q * q).sqrt()
        };
        (ssmin, ssmax)
    } else if ga < fhmx {
        let as_ = one + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let q = ga / fhmx;
        let au = q * q;
        let c = two / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        (fhmn * c, fhmx / c)
    } else {
        let au = fhmx / ga;
        if au == zero {
            // g so large that fhmx/g underflowed: ssmin ~ f*h/g, ssmax ~ g.
            ((fhmn * fhmx) / ga, ga)
        } else {
            let as_ = one + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let qs = as_ * au;
            let qt = at * au;
            let c = one / ((one + qs * qs).sqrt() + (one + qt * qt).sqrt());
            // The reference doubles ssmin in two steps; kept as-is.
            let ssmin = (fhmn * c) * au;
            let ssmin = ssmin + ssmin;
            let ssmax = ga / (c + c);
            (ssmin, ssmax)
        }
    }
}
