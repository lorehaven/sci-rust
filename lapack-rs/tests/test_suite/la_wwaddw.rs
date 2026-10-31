//! Unit tests for `la_wwaddw`, with expected values hand-computed by
//! stepping through the reference's exact arithmetic.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::la_wwaddw::{cla_wwaddw, dla_wwaddw, sla_wwaddw, zla_wwaddw};
    use num_core::complex::Complex;

    /// Every value below is exactly representable, so `S = (S+S)-S` is a
    /// true no-op (no rounding ever occurred in `X(I)+W(I)`, so `S` already
    /// equals `X(I)+W(I)` exactly). `Y` is then untouched: `(X(I)-S)+W(I) =
    /// (X(I)-(X(I)+W(I)))+W(I) = -W(I)+W(I) = 0`, added to the unchanged
    /// `Y(I)`. `x = [1, 2]`, `w = [3, 4]`, `y = [0.5, -1.0]` starting
    /// values.
    #[test]
    fn exact_case_leaves_y_unchanged() {
        let mut x = FortranArray::new(&[1.0, 2.0_f64], &[2]);
        let mut y = FortranArray::new(&[0.5, -1.0_f64], &[2]);
        let w = FortranArray::new(&[3.0, 4.0_f64], &[2]);
        dla_wwaddw(2, &mut x, &mut y, &w);
        // x := x + w
        assert_eq!(x.get_data(), &[4.0, 6.0]);
        // y := (x_old - x_new) + w + y_old = 0 + y_old
        assert_eq!(y.get_data(), &[0.5, -1.0]);
    }

    /// A single-precision case where `X(I)+W(I)` actually rounds:
    /// `x = 1.0`, `w = f32::EPSILON/2` (half a ULP at 1.0, so `x+w` rounds
    /// to nearest-even back down to exactly `1.0`). The whole addend is
    /// then recovered losslessly in `y` instead of vanishing.
    #[test]
    fn rounding_is_recovered_in_y() {
        let half_ulp = f32::EPSILON / 2.0;
        let mut x = FortranArray::new(&[1.0_f32], &[1]);
        let mut y = FortranArray::new(&[0.0_f32], &[1]);
        let w = FortranArray::new(&[half_ulp], &[1]);
        sla_wwaddw(1, &mut x, &mut y, &w);
        // x + w rounds to nearest-even, which rounds a half-ULP tie down to
        // the even value 1.0 - the addend would vanish in x alone.
        assert_eq!(x.get_data(), &[1.0]);
        // y recovers exactly what x's rounding dropped.
        assert_eq!(y.get_data(), &[half_ulp]);
    }

    /// Complex forms apply the identical transformation component-wise
    /// (real and imaginary parts never interact in `+`/`-`), on exactly
    /// representable values.
    #[test]
    fn complex_form_matches_real_component_wise() {
        let mut x = FortranArray::new(&[Complex::new(1.0_f64, 2.0)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1]);
        let w = FortranArray::new(&[Complex::new(3.0_f64, -1.0)], &[1]);
        zla_wwaddw(1, &mut x, &mut y, &w);
        assert_eq!(x.get_data(), &[Complex::new(4.0, 1.0)]);
        assert_eq!(y.get_data(), &[Complex::new(0.0, 0.0)]);
    }

    /// `cla_wwaddw` is `zla_wwaddw`'s single-precision counterpart, same
    /// shape.
    #[test]
    fn complex_single_precision_form() {
        let mut x = FortranArray::new(&[Complex::new(1.0_f32, 0.0)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(0.0_f32, 0.0)], &[1]);
        let w = FortranArray::new(&[Complex::new(2.0_f32, 5.0)], &[1]);
        cla_wwaddw(1, &mut x, &mut y, &w);
        assert_eq!(x.get_data(), &[Complex::new(3.0, 5.0)]);
        assert_eq!(y.get_data(), &[Complex::new(0.0, 0.0)]);
    }

    /// A non-positive length is a no-op.
    #[test]
    fn zero_length_leaves_everything_alone() {
        let mut x = FortranArray::new(&[7.0_f64], &[1]);
        let mut y = FortranArray::new(&[8.0_f64], &[1]);
        let w = FortranArray::new(&[9.0_f64], &[1]);
        dla_wwaddw(0, &mut x, &mut y, &w);
        assert_eq!(x.get_data(), &[7.0]);
        assert_eq!(y.get_data(), &[8.0]);
    }
}
