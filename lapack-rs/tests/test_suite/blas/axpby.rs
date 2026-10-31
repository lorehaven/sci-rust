//! Unit tests for `axpby`, with expected values hand-computed from
//! `y := alpha*x + beta*y`.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::axpby::{caxpby, daxpby, saxpby, zaxpby};
    use num_core::complex::Complex;

    /// `x = [1,2,3]`, `y = [10,20,30]`, `alpha=3`, `beta=2`:
    /// `y := 3*x + 2*y = [3+20, 6+40, 9+60] = [23, 46, 69]`.
    #[test]
    fn unit_stride() {
        let x = FortranArray::new(&[1.0, 2.0, 3.0_f64], &[3]);
        let mut y = FortranArray::new(&[10.0, 20.0, 30.0_f64], &[3]);
        daxpby(3, 3.0, &x, 1, 2.0, &mut y, 1);
        assert_eq!(y.get_data(), &[23.0, 46.0, 69.0]);
    }

    /// `alpha = 0`, `beta = 2`: delegates to a pure scale, `x` is never
    /// read (so a NaN in `x` wouldn't poison the result).
    #[test]
    fn zero_alpha_scales_y_without_reading_x() {
        let x = FortranArray::new(&[f64::NAN, f64::NAN], &[2]);
        let mut y = FortranArray::new(&[5.0, 7.0_f64], &[2]);
        daxpby(2, 0.0, &x, 1, 2.0, &mut y, 1);
        assert_eq!(y.get_data(), &[10.0, 14.0]);
    }

    /// `alpha = 0`, `beta = 0`: falls through to the general formula,
    /// zeroing y (not the fast-scale path, since that only triggers for
    /// `beta != 0`).
    #[test]
    fn zero_alpha_and_beta_zeroes_y() {
        let x = FortranArray::new(&[1.0, 2.0_f64], &[2]);
        let mut y = FortranArray::new(&[5.0, 7.0_f64], &[2]);
        daxpby(2, 0.0, &x, 1, 0.0, &mut y, 1);
        assert_eq!(y.get_data(), &[0.0, 0.0]);
    }

    /// A non-positive length is a no-op.
    #[test]
    fn zero_length_leaves_everything_alone() {
        let x = FortranArray::new(&[1.0_f64], &[1]);
        let mut y = FortranArray::new(&[9.0_f64], &[1]);
        daxpby(0, 5.0, &x, 1, 5.0, &mut y, 1);
        assert_eq!(y.get_data(), &[9.0]);
    }

    /// A negative `incy` walks `y` from the opposite end while `x` still
    /// walks forward: `y(2)` pairs with `x(1)`, `y(1)` pairs with `x(2)`.
    #[test]
    fn negative_strides() {
        let x = FortranArray::new(&[1.0, 2.0_f64], &[2]);
        let mut y = FortranArray::new(&[10.0, 20.0_f64], &[2]);
        daxpby(2, 1.0, &x, 1, 1.0, &mut y, -1);
        // y(1) := y(1) + x(2) = 10 + 2 = 12; y(2) := y(2) + x(1) = 20 + 1 = 21.
        assert_eq!(y.get_data(), &[12.0, 21.0]);
    }

    /// `saxpby` is `daxpby`'s single-precision counterpart.
    #[test]
    fn single_precision_form() {
        let x = FortranArray::new(&[1.0_f32, 2.0], &[2]);
        let mut y = FortranArray::new(&[10.0_f32, 20.0], &[2]);
        saxpby(2, 2.0, &x, 1, 3.0, &mut y, 1);
        assert_eq!(y.get_data(), &[32.0, 64.0]);
    }

    /// Complex forms apply the identical formula component-wise.
    #[test]
    fn complex_form() {
        let x = FortranArray::new(&[Complex::new(1.0_f64, 1.0)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(2.0_f64, 0.0)], &[1]);
        zaxpby(
            1,
            Complex::new(2.0, 0.0),
            &x,
            1,
            Complex::new(1.0, 0.0),
            &mut y,
            1,
        );
        // y := 2*(1+i) + 1*2 = (2+2i) + 2 = 4+2i.
        assert_eq!(y.get_data()[0], Complex::new(4.0, 2.0));
    }

    /// `caxpby` is `zaxpby`'s single-precision counterpart.
    #[test]
    fn complex_single_precision_form() {
        let x = FortranArray::new(&[Complex::new(1.0_f32, 0.0)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(0.0_f32, 1.0)], &[1]);
        caxpby(
            1,
            Complex::new(1.0, 0.0),
            &x,
            1,
            Complex::new(1.0, 0.0),
            &mut y,
            1,
        );
        assert_eq!(y.get_data()[0], Complex::new(1.0, 1.0));
    }
}
