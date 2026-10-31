#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use lapack_rs::blas::cabs1::*;

    /// The 1-norm, not the modulus: for 3-4i the modulus is 5 but CABS1 is 7.
    #[test]
    fn test_is_the_one_norm() {
        assert_eq!(scabs1(num_core::complex::Complex::new(3.0_f32, -4.0)), 7.0);
        assert_eq!(dcabs1(num_core::complex::Complex::new(-3.0_f64, 4.0)), 7.0);
    }

    #[test]
    fn test_zero() {
        assert_eq!(scabs1(num_core::complex::Complex::new(0.0_f32, -0.0)), 0.0);
    }
}
