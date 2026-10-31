//! Unit tests for `la_lin_berr`, with expected values hand-computed by
//! stepping through the reference's exact formula. `safmin` is tiny enough
//! (`~2.2e-308` for `f64`) that `safe1 = (nz+1)*safmin` is negligible next
//! to the magnitudes used below, so expected values are exact to within
//! ordinary floating point tolerance.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::la_lin_berr::{cla_lin_berr, dla_lin_berr};
    use num_core::complex::Complex;

    /// `n = 2`, `nrhs = 2`. Column-major: `res = [[1,-3],[2,4]]`,
    /// `ayb = [[10,0],[5,8]]`.
    ///
    /// `berr[0] = max((safe1+|1|)/10, (safe1+|2|)/5) = max(0.1, 0.4) = 0.4`.
    /// `berr[1]`: row 0 has `ayb = 0`, skipped entirely; row 1 gives
    /// `(safe1+|4|)/8 = 0.5`.
    #[test]
    fn hand_computed_two_by_two() {
        let res = FortranArray::new(&[1.0, 2.0, -3.0, 4.0_f64], &[2, 2]);
        let ayb = FortranArray::new(&[10.0, 5.0, 0.0, 8.0_f64], &[2, 2]);
        let mut berr = FortranArray::new(&[0.0, 0.0_f64], &[2]);
        dla_lin_berr(2, 2, 2, &res, &ayb, &mut berr);
        assert!((berr.get_data()[0] - 0.4).abs() < 1e-12);
        assert!((berr.get_data()[1] - 0.5).abs() < 1e-12);
    }

    /// A zero `ayb` entry is skipped (never divides by zero) rather than
    /// contributing `+infinity`, matching the reference's "if AYB is
    /// exactly 0, the true residual must also be 0" comment - since it's
    /// simply never read from at all, not compared against.
    #[test]
    fn zero_ayb_column_gives_zero_berr() {
        let res = FortranArray::new(&[5.0, 5.0_f64], &[2, 1]);
        let ayb = FortranArray::new(&[0.0, 0.0_f64], &[2, 1]);
        let mut berr = FortranArray::new(&[0.0_f64], &[1]);
        dla_lin_berr(2, 2, 1, &res, &ayb, &mut berr);
        assert_eq!(berr.get_data()[0], 0.0);
    }

    /// The complex form uses `CABS1(z) = |Re(z)| + |Im(z)|`, not the true
    /// Euclidean magnitude: `res = 3 - 4i` gives `cabs1 = 7`, not `5`.
    #[test]
    fn complex_form_uses_cabs1_not_euclidean_norm() {
        let res = FortranArray::new(&[Complex::new(3.0_f64, -4.0)], &[1, 1]);
        let ayb = FortranArray::new(&[14.0_f64], &[1, 1]);
        let mut berr = FortranArray::new(&[0.0_f64], &[1]);
        // ZLA_LIN_BERR is the f64 complex form.
        lapack_rs::la_lin_berr::zla_lin_berr(1, 1, 1, &res, &ayb, &mut berr);
        assert!((berr.get_data()[0] - 0.5).abs() < 1e-12);
    }

    /// `cla_lin_berr` is `zla_lin_berr`'s single-precision counterpart.
    #[test]
    fn complex_single_precision_form() {
        let res = FortranArray::new(&[Complex::new(3.0_f32, -4.0)], &[1, 1]);
        let ayb = FortranArray::new(&[14.0_f32], &[1, 1]);
        let mut berr = FortranArray::new(&[0.0_f32], &[1]);
        cla_lin_berr(1, 1, 1, &res, &ayb, &mut berr);
        assert!((berr.get_data()[0] - 0.5).abs() < 1e-6);
    }
}
