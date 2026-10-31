//! Computes the eigenvalues and eigenvectors of a 2-by-2 complex symmetric matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laesy` computes the eigendecomposition of a 2-by-2 symmetric matrix
//!
//! ```text
//! [ A  B ]
//! [ B  C ]
//! ```
//!
//! provided the norm of the matrix of eigenvectors is larger than some threshold value.
//!
//! `RT1` is the eigenvalue of larger absolute value, and `RT2` of smaller absolute value.
//! If the eigenvectors are computed, then on return `(CS1, SN1)` is the unit eigenvector for `RT1`, hence
//!
//! ```text
//! [  CS1   SN1 ]   [ A  B ]   [ CS1  -SN1 ]   [ RT1   0  ]
//! [ -SN1   CS1 ] · [ B  C ] · [ SN1   CS1 ] = [  0   RT2 ]
//! ```
//!
//! # Arguments
//! - `a`: The (1, 1) element of input matrix.
//! - `b`: The (1, 2) element of input matrix. The (2, 1) element is also given by `b`, since the 2-by-2 matrix is symmetric.
//! - `c`: The (2, 2) element of input matrix.
//! - `rt1`: The eigenvalue of larger modulus (output).
//! - `rt2`: The eigenvalue of smaller modulus (output).
//! - `evscal`: The complex value by which the eigenvector matrix was scaled to make it orthonormal (output).
//!   If `evscal` is zero, the eigenvectors were not computed. This means one of two things:
//!   the 2-by-2 matrix could not be diagonalized, or the norm of the matrix of eigenvectors
//!   before scaling was larger than the threshold value `THRESH`.
//! - `cs1`: If `evscal != 0`, part of the unit right eigenvector for `RT1` (output).
//! - `sn1`: If `evscal != 0`, part of the unit right eigenvector for `RT1` (output).
//!
//! # Note
//! This function is part of the LAPACK library.

use crate::helpers::complex_math::{cdiv, csqrt};

/// Complex Single Precision implementation of laesy
pub fn claesy(
    a: num_core::complex::Complex<f32>,
    b: num_core::complex::Complex<f32>,
    c: num_core::complex::Complex<f32>,
    rt1: &mut num_core::complex::Complex<f32>,
    rt2: &mut num_core::complex::Complex<f32>,
    evscal: &mut num_core::complex::Complex<f32>,
    cs1: &mut num_core::complex::Complex<f32>,
    sn1: &mut num_core::complex::Complex<f32>,
) {
    laesy(a, b, c, rt1, rt2, evscal, cs1, sn1);
}

/// Complex Double Precision implementation of laesy
pub fn zlaesy(
    a: num_core::complex::Complex<f64>,
    b: num_core::complex::Complex<f64>,
    c: num_core::complex::Complex<f64>,
    rt1: &mut num_core::complex::Complex<f64>,
    rt2: &mut num_core::complex::Complex<f64>,
    evscal: &mut num_core::complex::Complex<f64>,
    cs1: &mut num_core::complex::Complex<f64>,
    sn1: &mut num_core::complex::Complex<f64>,
) {
    laesy(a, b, c, rt1, rt2, evscal, cs1, sn1);
}

fn laesy<T>(
    a: num_core::complex::Complex<T>,
    b: num_core::complex::Complex<T>,
    c: num_core::complex::Complex<T>,
    rt1: &mut num_core::complex::Complex<T>,
    rt2: &mut num_core::complex::Complex<T>,
    evscal: &mut num_core::complex::Complex<T>,
    cs1: &mut num_core::complex::Complex<T>,
    sn1: &mut num_core::complex::Complex<T>,
) where
    T: num_core::traits::Float,
{
    // Parameters
    const THRESH: f64 = 0.1;

    let zero = T::zero();
    let one = T::one();
    let half = T::from(0.5).unwrap();
    let cone = num_core::complex::Complex::new(one, zero);

    // Special case: The matrix is actually diagonal.
    // To avoid divide by zero later, we treat this case separately.
    if b.norm() == zero {
        *rt1 = a;
        *rt2 = c;
        if rt1.norm() < rt2.norm() {
            std::mem::swap(&mut (*rt1), &mut (*rt2));
            *cs1 = num_core::complex::Complex::new(zero, zero);
            *sn1 = cone;
        } else {
            *cs1 = cone;
            *sn1 = num_core::complex::Complex::new(zero, zero);
        }
    } else {
        // Compute the eigenvalues and eigenvectors.
        // The characteristic equation is
        //    lambda^2 - (A+C) lambda + (A*C - B*B)
        // and we solve it using the quadratic formula.

        let s = (a + c) * num_core::complex::Complex::new(half, zero);
        let mut t = (a - c) * num_core::complex::Complex::new(half, zero);

        // Take the square root carefully to avoid over/under flow.
        let babs = b.norm();
        let tabs = t.norm();
        let z = if babs > tabs { babs } else { tabs };

        if z > zero {
            let t_over_z = cdiv(t, num_core::complex::Complex::new(z, zero));
            let b_over_z = cdiv(b, num_core::complex::Complex::new(z, zero));
            t = num_core::complex::Complex::new(z, zero)
                * csqrt(t_over_z * t_over_z + b_over_z * b_over_z);
        }

        // Compute the two eigenvalues. RT1 and RT2 are exchanged
        // if necessary so that RT1 will have the greater magnitude.
        *rt1 = s + t;
        *rt2 = s - t;
        if rt1.norm() < rt2.norm() {
            std::mem::swap(&mut (*rt1), &mut (*rt2));
        }

        // Choose CS1 = 1 and SN1 to satisfy the first equation, then
        // scale the components of this eigenvector so that the matrix
        // of eigenvectors X satisfies X * X^T = I. (No scaling is
        // done if the norm of the eigenvalue matrix is less than THRESH.)
        *sn1 = cdiv(*rt1 - a, b);
        let tabs = sn1.norm();

        // Compute T = sqrt(1 + sn1**2), using complex arithmetic throughout:
        // sn1 is complex, so sn1**2 is complex and T is generally complex.
        let t = if tabs > one {
            // If |sn1| > 1, factor out |sn1| for numerical stability
            // T = |sn1| * sqrt((1/|sn1|)**2 + (sn1/|sn1|)**2)
            let tabs_recip = one / tabs;
            let sn1_over_tabs = cdiv(*sn1, num_core::complex::Complex::new(tabs, zero));
            num_core::complex::Complex::new(tabs, zero)
                * csqrt(
                    num_core::complex::Complex::new(tabs_recip * tabs_recip, zero)
                        + sn1_over_tabs * sn1_over_tabs,
                )
        } else {
            // T = sqrt(1 + sn1**2)
            csqrt(cone + *sn1 * *sn1)
        };

        let evnorm = t.norm();
        let thresh = T::from(THRESH).unwrap();
        if evnorm >= thresh {
            *evscal = cdiv(cone, t);
            *cs1 = *evscal;
            *sn1 *= *evscal;
        } else {
            *evscal = num_core::complex::Complex::new(zero, zero);
        }
    }
}
