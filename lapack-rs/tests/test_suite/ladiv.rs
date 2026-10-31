//! Unit tests for `ladiv`, with expected values taken from reference LAPACK
//! `SLADIV`/`DLADIV`/`CLADIV`/`ZLADIV`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use lapack_rs::ladiv::{cladiv, dladiv, zladiv};
    use num_core::complex::Complex;

    #[test]
    fn real_division() {
        // (1+2i) / (3+4i) = (11+2i)/25 = 0.44 + 0.08i.
        let (p, q) = dladiv(1.0, 2.0, 3.0, 4.0);
        assert!((p - 0.44).abs() < 1e-12);
        assert!((q - 0.08).abs() < 1e-12);
    }

    #[test]
    fn real_divisor() {
        let (p, q) = dladiv(6.0, 4.0, 2.0, 0.0);
        assert_eq!((p, q), (3.0, 2.0));
    }

    #[test]
    fn complex_wrapper_matches_real_kernel() {
        let x = Complex::new(1.0_f64, 2.0);
        let y = Complex::new(3.0_f64, 4.0);
        let z = zladiv(x, y);
        let (p, q) = dladiv(1.0, 2.0, 3.0, 4.0);
        assert_eq!(z, Complex::new(p, q));
    }

    #[test]
    fn single_precision() {
        let z = cladiv(Complex::new(1.0_f32, 0.0), Complex::new(0.0, 1.0));
        // 1/i = -i.
        assert!((z.re - 0.0).abs() < 1e-6);
        assert!((z.im - (-1.0)).abs() < 1e-6);
    }

    /// Large operands that would overflow a naive `(ac+bd)/(c^2+d^2)`
    /// division stay finite through `ladiv`'s rescaling.
    #[test]
    fn large_operands_stay_finite() {
        let big = 1e200_f64;
        let (p, q) = dladiv(big, big, big, -big);
        assert!(p.is_finite() && q.is_finite());
        // (big + big*i)/(big - big*i) = i.
        assert!((p - 0.0).abs() < 1e-9);
        assert!((q - 1.0).abs() < 1e-9);
    }
}
