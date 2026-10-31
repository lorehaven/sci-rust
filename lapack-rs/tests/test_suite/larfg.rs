//! Unit tests for `larfg`, with expected values taken from reference LAPACK
//! `SLARFG`/`DLARFG`/`CLARFG`/`ZLARFG`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::larfg::{dlarfg, zlarfg};
    use num_core::complex::Complex;

    /// `H * (alpha; x) = (beta; 0)` should hold to within a tolerance for a
    /// hand-picked case: `alpha=3, x=[4]` -> `beta = -5` (norm-preserving,
    /// sign chosen opposite `alpha`).
    #[test]
    fn real_reflector_beta_matches_the_norm() {
        let mut alpha = 3.0_f64;
        let mut x = FortranArray::new(&[4.0_f64], &[1]);
        let mut tau = 0.0_f64;
        dlarfg(2, &mut alpha, &mut x, 1, &mut tau);
        assert!((alpha - (-5.0)).abs() < 1e-12);
        // tau = (beta-alpha)/beta = (-5-3)/-5 = 1.6
        assert!((tau - 1.6).abs() < 1e-12);
    }

    #[test]
    fn all_zero_x_gives_tau_zero() {
        let mut alpha = 7.0_f64;
        let mut x = FortranArray::new(&[0.0_f64; 2], &[2]);
        let mut tau = -1.0_f64;
        dlarfg(3, &mut alpha, &mut x, 1, &mut tau);
        assert_eq!(tau, 0.0);
        assert_eq!(alpha, 7.0); // alpha (beta) left untouched when tau=0.
    }

    #[test]
    fn n_le_one_gives_tau_zero() {
        let mut alpha = 5.0_f64;
        let mut x = FortranArray::new(&[0.0_f64; 1], &[1]);
        let mut tau = -1.0_f64;
        dlarfg(1, &mut alpha, &mut x, 1, &mut tau);
        assert_eq!(tau, 0.0);
        assert_eq!(alpha, 5.0);
    }

    #[test]
    fn complex_beta_is_real() {
        let mut alpha = Complex::new(3.0_f64, 4.0);
        let mut x = FortranArray::new(&[Complex::new(1.0_f64, 1.0)], &[1]);
        let mut tau = Complex::new(0.0, 0.0);
        zlarfg(2, &mut alpha, &mut x, 1, &mut tau);
        // beta is always real for the complex forms.
        assert_eq!(alpha.im, 0.0);
    }

    /// `x` all zero and `alpha` already real: `H = I`.
    #[test]
    fn complex_real_alpha_zero_x_gives_tau_zero() {
        let mut alpha = Complex::new(9.0_f64, 0.0);
        let mut x = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1]);
        let mut tau = Complex::new(-1.0, -1.0);
        zlarfg(2, &mut alpha, &mut x, 1, &mut tau);
        assert_eq!(tau, Complex::new(0.0, 0.0));
    }
}
