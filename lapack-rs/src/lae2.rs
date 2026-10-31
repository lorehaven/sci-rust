//! Eigenvalues of a real symmetric 2-by-2 matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lae2` computes the two eigenvalues of the real symmetric 2-by-2 matrix
//!
//! ```text
//! [ a  b ]
//! [ b  c ]
//! ```
//!
//! returning `rt1` (the eigenvalue of larger absolute value) and `rt2` (of
//! smaller absolute value). It is the eigenvalue-only companion of
//! [`crate::laev2`], which also produces the rotation.
//!
//! # Arguments
//! - `a`: The `(1, 1)` element.
//! - `b`: The `(1, 2)` (and `(2, 1)`) element.
//! - `c`: The `(2, 2)` element.
//! - `rt1`: On exit, the eigenvalue of larger absolute value.
//! - `rt2`: On exit, the eigenvalue of smaller absolute value.
//!
//! # Note
//! `rt2` is formed as `(acmx/rt1)*acmn - (b/rt1)*b` rather than the naive
//! `product / rt1`, which keeps the small eigenvalue accurate even when `rt1`
//! is large. This function is part of the LAPACK library.

/// Real Single Precision implementation of lae2
pub fn slae2(a: f32, b: f32, c: f32, rt1: &mut f32, rt2: &mut f32) {
    let (r1, r2) = lae2(a, b, c);
    *rt1 = r1;
    *rt2 = r2;
}

/// Real Double Precision implementation of lae2
pub fn dlae2(a: f64, b: f64, c: f64, rt1: &mut f64, rt2: &mut f64) {
    let (r1, r2) = lae2(a, b, c);
    *rt1 = r1;
    *rt2 = r2;
}

/// Returns `(rt1, rt2)`, the eigenvalues of larger and smaller absolute value.
pub(crate) fn lae2<T: num_core::traits::Float>(a: T, b: T, c: T) -> (T, T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let half = one / two;

    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    // Order the diagonal by magnitude so the accurate `rt2` formula uses them.
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };

    // rt = sqrt(df^2 + (2b)^2), computed via the larger operand to avoid
    // overflow in the square.
    let rt = if adf > ab {
        let q = ab / adf;
        adf * (one + q * q).sqrt()
    } else if adf < ab {
        let q = adf / ab;
        ab * (one + q * q).sqrt()
    } else {
        // adf == ab, including both zero.
        ab * two.sqrt()
    };

    if sm < zero {
        let rt1 = half * (sm - rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b)
    } else if sm > zero {
        let rt1 = half * (sm + rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b)
    } else {
        // sm == 0: the eigenvalues are +/- rt/2.
        (half * rt, -half * rt)
    }
}
