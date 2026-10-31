//! Unit tests for `rscl`, with expected values taken from reference LAPACK
//! `SRSCL`/`DRSCL`/`CRSCL`/`ZRSCL`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::rscl::{crscl, drscl};
    use num_core::complex::Complex;

    #[test]
    fn real_scales_by_the_reciprocal() {
        let mut x = FortranArray::new(&[6.0_f64, -4.0], &[2]);
        drscl(2, 2.0, &mut x, 1);
        assert_eq!(x.get_data(), &[3.0, -2.0]);
    }

    #[test]
    fn real_n_zero_is_a_no_op() {
        let mut x = FortranArray::new(&[1.0_f64], &[1]);
        drscl(0, 5.0, &mut x, 1);
        assert_eq!(x.get_data()[0], 1.0);
    }

    /// A real `alpha` (zero imaginary part) defers to `csrscl`, which is
    /// exactly the same problem restricted to a real divisor.
    #[test]
    fn complex_with_real_alpha_matches_csrscl() {
        let mut x = FortranArray::new(&[Complex::new(6.0_f32, 4.0)], &[1]);
        crscl(1, Complex::new(2.0, 0.0), &mut x, 1);
        let v = x.get_data()[0];
        assert!((v - Complex::new(3.0, 2.0)).norm() < 1e-6);
    }

    /// A purely imaginary `alpha`: `x / (bi) = x * (-i/b)`.
    #[test]
    fn complex_with_purely_imaginary_alpha() {
        let mut x = FortranArray::new(&[Complex::new(0.0_f32, 4.0)], &[1]);
        crscl(1, Complex::new(0.0, 2.0), &mut x, 1);
        // (4i) / (2i) = 2.
        let v = x.get_data()[0];
        assert!((v - Complex::new(2.0, 0.0)).norm() < 1e-6);
    }

    #[test]
    fn complex_general_case() {
        // (1+i) / (1+i) = 1.
        let mut x = FortranArray::new(&[Complex::new(1.0_f32, 1.0)], &[1]);
        crscl(1, Complex::new(1.0, 1.0), &mut x, 1);
        let v = x.get_data()[0];
        assert!((v - Complex::new(1.0, 0.0)).norm() < 1e-6);
    }

    #[test]
    fn complex_n_zero_is_a_no_op() {
        let mut x = FortranArray::new(&[Complex::new(1.0_f32, 2.0)], &[1]);
        crscl(0, Complex::new(3.0, 4.0), &mut x, 1);
        assert_eq!(x.get_data()[0], Complex::new(1.0, 2.0));
    }
}
