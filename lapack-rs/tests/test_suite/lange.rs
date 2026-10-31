//! Unit tests for `lange`, with expected values taken from reference LAPACK
//! `SLANGE`/`DLANGE`/`CLANGE`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lange::{clange, dlange, slange};
    use lapack_rs::options::Norm;
    use num_core::complex::Complex;

    /// Column-major 2x2 matrix `[[1, 3], [2, 4]]` (column 1 is rows 1,2 = 1,2;
    /// column 2 is 3,4).
    fn a_2x2() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
    }

    #[test]
    fn max_norm() {
        let a = a_2x2();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        assert_eq!(dlange(Norm::Max, 2, 2, &a, 2, &mut work), 4.0);
    }

    #[test]
    fn one_norm_is_max_column_sum() {
        let a = a_2x2();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        // Column sums: 1+2 = 3, 3+4 = 7 -> 7.
        assert_eq!(dlange(Norm::One, 2, 2, &a, 2, &mut work), 7.0);
    }

    #[test]
    fn inf_norm_is_max_row_sum() {
        let a = a_2x2();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        // Row sums: 1+3 = 4, 2+4 = 6 -> 6.
        assert_eq!(dlange(Norm::Inf, 2, 2, &a, 2, &mut work), 6.0);
    }

    #[test]
    fn frobenius_norm() {
        let a = a_2x2();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        // sqrt(1+4+9+16) = sqrt(30).
        let v = dlange(Norm::Frobenius, 2, 2, &a, 2, &mut work);
        assert!((v - 30.0_f64.sqrt()).abs() < 1e-12);
    }

    /// The `'1'`/`'O'`, `'F'`/`'E'` aliases select the same norm.
    #[test]
    fn aliases_agree() {
        let a = a_2x2();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        let one = dlange(Norm::from_char('1').unwrap(), 2, 2, &a, 2, &mut work);
        let o = dlange(Norm::from_char('O').unwrap(), 2, 2, &a, 2, &mut work);
        assert_eq!(one, o);
    }

    /// An empty matrix has norm zero for every norm type.
    #[test]
    fn empty_matrix_is_zero() {
        let a = FortranArray::new(&[0.0_f32; 1], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f32; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(slange(norm, 0, 3, &a, 1, &mut work), 0.0);
            assert_eq!(slange(norm, 3, 0, &a, 1, &mut work), 0.0);
        }
    }

    /// A NaN anywhere propagates to the max-based norms.
    #[test]
    fn nan_propagates() {
        let a = FortranArray::new(&[1.0_f64, f64::NAN, 3.0, 4.0], &[2, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        assert!(dlange(Norm::Max, 2, 2, &a, 2, &mut work).is_nan());
        assert!(dlange(Norm::One, 2, 2, &a, 2, &mut work).is_nan());
        assert!(dlange(Norm::Inf, 2, 2, &a, 2, &mut work).is_nan());
    }

    /// For complex entries every absolute value is the modulus `sqrt(re^2+im^2)`.
    #[test]
    fn complex_uses_modulus() {
        // Single 1x1 entry 3 + 4i has modulus 5 for every norm.
        let a = FortranArray::new(&[Complex::new(3.0_f32, 4.0)], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f32; 1], &[1]);
        assert_eq!(clange(Norm::Max, 1, 1, &a, 1, &mut work), 5.0);
        assert_eq!(clange(Norm::One, 1, 1, &a, 1, &mut work), 5.0);
        assert_eq!(clange(Norm::Inf, 1, 1, &a, 1, &mut work), 5.0);
        assert!((clange(Norm::Frobenius, 1, 1, &a, 1, &mut work) - 5.0).abs() < 1e-6);
    }
}
