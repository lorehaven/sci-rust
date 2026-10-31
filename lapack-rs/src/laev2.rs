//! Eigendecomposition of a symmetric/Hermitian 2-by-2 matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laev2` computes the eigenvalues and the eigenvector rotation of the 2-by-2
//! matrix
//!
//! ```text
//! [ a  b ]              [ a       b ]
//! [ b  c ]   (real)  or [ conj(b) c ]   (Hermitian, complex)
//! ```
//!
//! On exit `rt1` is the eigenvalue of larger absolute value, `rt2` of smaller,
//! and `(cs1, sn1)` is the unit right eigenvector for `rt1`, so that
//!
//! ```text
//! [  cs1  conj(sn1) ] [ a  b ] [ cs1  -conj(sn1) ]   [ rt1   0 ]
//! [ -sn1  cs1       ] [ b  c ] [ sn1   cs1       ] = [  0   rt2 ]
//! ```
//!
//! # Arguments
//! - `a`: The `(1, 1)` element.
//! - `b`: The `(1, 2)` element (the `(2, 1)` element is `conj(b)`).
//! - `c`: The `(2, 2)` element.
//! - `rt1`: On exit, the eigenvalue of larger absolute value (real).
//! - `rt2`: On exit, the eigenvalue of smaller absolute value (real).
//! - `cs1`: On exit, the cosine of the eigenvector rotation (real).
//! - `sn1`: On exit, the sine of the eigenvector rotation.
//!
//! # Note
//! The eigenvalue computation matches [`crate::lae2`] exactly. The complex
//! Hermitian forms reduce to the real routine: with `w = conj(b)/|b|` (or `1`
//! when `b = 0`), the real routine is run on `Re(a)`, `|b|`, `Re(c)` and the
//! resulting real sine is turned back into the complex `sn1 = w * t`. This
//! function is part of the LAPACK library.

use num_core::complex::Complex;

use crate::lae2::lae2;

/// Real Single Precision implementation of laev2
pub fn slaev2(a: f32, b: f32, c: f32, rt1: &mut f32, rt2: &mut f32, cs1: &mut f32, sn1: &mut f32) {
    let (r1, r2, c1, s1) = laev2(a, b, c);
    *rt1 = r1;
    *rt2 = r2;
    *cs1 = c1;
    *sn1 = s1;
}

/// Real Double Precision implementation of laev2
pub fn dlaev2(a: f64, b: f64, c: f64, rt1: &mut f64, rt2: &mut f64, cs1: &mut f64, sn1: &mut f64) {
    let (r1, r2, c1, s1) = laev2(a, b, c);
    *rt1 = r1;
    *rt2 = r2;
    *cs1 = c1;
    *sn1 = s1;
}

/// Complex Single Precision implementation of laev2
pub fn claev2(
    a: Complex<f32>,
    b: Complex<f32>,
    c: Complex<f32>,
    rt1: &mut f32,
    rt2: &mut f32,
    cs1: &mut f32,
    sn1: &mut Complex<f32>,
) {
    *sn1 = claev2_reduce(a, b, c, rt1, rt2, cs1);
}

/// Complex Double Precision implementation of laev2
pub fn zlaev2(
    a: Complex<f64>,
    b: Complex<f64>,
    c: Complex<f64>,
    rt1: &mut f64,
    rt2: &mut f64,
    cs1: &mut f64,
    sn1: &mut Complex<f64>,
) {
    *sn1 = claev2_reduce(a, b, c, rt1, rt2, cs1);
}

/// The complex reduction shared by [`claev2`] and [`zlaev2`]: run the real
/// routine on the real parts and `|b|`, then rotate the real sine back into the
/// complex plane. Returns `sn1`.
fn claev2_reduce<T: num_core::traits::Float>(
    a: Complex<T>,
    b: Complex<T>,
    c: Complex<T>,
    rt1: &mut T,
    rt2: &mut T,
    cs1: &mut T,
) -> Complex<T> {
    let babs = b.norm();
    // w carries b's phase; the identity phase when b is zero.
    let w = if babs == T::zero() {
        Complex::new(T::one(), T::zero())
    } else {
        b.conj() / babs
    };
    let (r1, r2, c1, t) = laev2(a.re, babs, c.re);
    *rt1 = r1;
    *rt2 = r2;
    *cs1 = c1;
    // gfortran evaluates `SN1 = W*T` as COMPLEX*REAL by promoting `t` to
    // `(t, 0)` and doing a full complex multiply, so the imaginary part is
    // `w.re*0 + w.im*t` -- which turns a `-0.0` into `+0.0`. A component-wise
    // `w * t` would keep the `-0.0` and disagree in the sign of a zero.
    w * Complex::new(t, T::zero())
}

/// Returns `(rt1, rt2, cs1, sn1)` for the real symmetric problem.
pub(crate) fn laev2<T: num_core::traits::Float>(a: T, b: T, c: T) -> (T, T, T, T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;

    // --- Eigenvalues (identical to lae2) plus the sign of rt1. -------------
    let (rt1, rt2) = lae2(a, b, c);
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let sm = a + c;

    // Recompute `rt` and `sgn1` locally; `lae2` does not expose them.
    let rt = if adf > ab {
        let q = ab / adf;
        adf * (one + q * q).sqrt()
    } else if adf < ab {
        let q = adf / ab;
        ab * (one + q * q).sqrt()
    } else {
        ab * two.sqrt()
    };
    let sgn1 = if sm < zero {
        -one
    } else {
        // sm > 0 and sm == 0 both take sgn1 = +1 in the reference.
        one
    };

    // --- Eigenvector rotation. --------------------------------------------
    let (cs, sgn2) = if df >= zero {
        (df + rt, one)
    } else {
        (df - rt, -one)
    };
    let acs = cs.abs();

    let (mut cs1, mut sn1) = if acs > ab {
        let ct = -tb / cs;
        let sn = one / (one + ct * ct).sqrt();
        (ct * sn, sn)
    } else if ab == zero {
        (one, zero)
    } else {
        let tn = -cs / tb;
        let cs1 = one / (one + tn * tn).sqrt();
        (cs1, tn * cs1)
    };

    // When the two signs agree the eigenvector is rotated a quarter turn.
    if sgn1 == sgn2 {
        let tn = cs1;
        cs1 = -sn1;
        sn1 = tn;
    }

    (rt1, rt2, cs1, sn1)
}
