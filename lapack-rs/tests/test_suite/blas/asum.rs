#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::blas::asum::*;

    /// Ground truth from reference BLAS SASUM: sum |x| over [1,-2,3,-4,5,-6].
    #[test]
    fn test_real_sums_absolute_values() {
        let x = FortranArray::new(&[1.0_f32, -2., 3., -4., 5., -6.], &[6]);
        assert_eq!(sasum(6, &x, 1), 21.0);
        // incx=2 visits elements 1, 3, 5: |1| + |3| + |5| = 9.
        assert_eq!(sasum(3, &x, 2), 9.0);
    }

    #[test]
    fn test_double_precision() {
        let x = FortranArray::new(&[1.0_f64, -2., 3.], &[3]);
        assert_eq!(dasum(3, &x, 1), 6.0);
    }

    /// Ground truth from reference BLAS SCASUM. The measure is the 1-norm
    /// |Re| + |Im| per element, not the modulus: for 3-4i that is 7, not 5.
    /// Total over [(3,-4), (1,1), (0,2)] is 7 + 2 + 2 = 11.
    #[test]
    fn test_complex_uses_the_one_norm_not_the_modulus() {
        let cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(3.0_f32, -4.0),
                num_core::complex::Complex::new(1.0, 1.0),
                num_core::complex::Complex::new(0.0, 2.0),
            ],
            &[3],
        );
        assert_eq!(scasum(3, &cx, 1), 11.0);
    }

    #[test]
    fn test_complex_double_precision() {
        let cx = FortranArray::new(&[num_core::complex::Complex::new(3.0_f64, -4.0)], &[1]);
        assert_eq!(dzasum(1, &cx, 1), 7.0);
    }

    /// Non-positive increments are a quick return, as in scal.
    #[test]
    fn test_non_positive_increment_returns_zero() {
        let x = FortranArray::new(&[1.0_f32, 2., 3.], &[3]);
        for inc in [0, -1] {
            assert_eq!(sasum(3, &x, inc), 0.0, "incx={inc}");
        }
        assert_eq!(sasum(0, &x, 1), 0.0);
    }
}
