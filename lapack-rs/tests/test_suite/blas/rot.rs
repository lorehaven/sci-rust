//! Unit tests for `rot`, with expected values taken from reference LAPACK
//! `SROT`/`CROT`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::blas::rot::{crot, csrot, drot, srot, zdrot};
    use num_core::complex::Complex;

    /// A 90-degree rotation (c = 0, s = 1) sends `(x, y)` to `(y, -x)`.
    #[test]
    fn quarter_turn_swaps_and_negates() {
        let mut x = FortranArray::new(&[1.0, 2.0, 3.0_f64], &[3]);
        let mut y = FortranArray::new(&[4.0, 5.0, 6.0_f64], &[3]);
        drot(3, &mut x, 1, &mut y, 1, 0.0, 1.0);
        // x_i := 0*x + 1*y = y;  y_i := 0*y - 1*x = -x.
        assert_eq!(x.get_data(), &[4.0, 5.0, 6.0]);
        assert_eq!(y.get_data(), &[-1.0, -2.0, -3.0]);
    }

    /// The identity rotation (c = 1, s = 0) leaves both vectors unchanged.
    #[test]
    fn identity_rotation_is_a_no_op() {
        let mut x = FortranArray::new(&[1.0, 2.0_f32], &[2]);
        let mut y = FortranArray::new(&[3.0, 4.0_f32], &[2]);
        srot(2, &mut x, 1, &mut y, 1, 1.0, 0.0);
        assert_eq!(x.get_data(), &[1.0, 2.0]);
        assert_eq!(y.get_data(), &[3.0, 4.0]);
    }

    /// A symmetric rotation with c = s = 0.5 on a single pair.
    #[test]
    fn general_real_rotation() {
        let mut x = FortranArray::new(&[2.0_f32], &[1]);
        let mut y = FortranArray::new(&[6.0_f32], &[1]);
        srot(1, &mut x, 1, &mut y, 1, 0.5, 0.5);
        // x := 0.5*2 + 0.5*6 = 4;  y := 0.5*6 - 0.5*2 = 2.
        assert_eq!(x.get_data(), &[4.0]);
        assert_eq!(y.get_data(), &[2.0]);
    }

    /// The complex form conjugates `s` in the `y` update: with a purely
    /// imaginary `s`, `conj(s) = -s`.
    #[test]
    fn complex_rotation_conjugates_s_in_the_y_update() {
        let s = Complex::new(0.0_f32, 1.0); // conj(s) = -i
        let mut x = FortranArray::new(&[Complex::new(1.0_f32, 0.0)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(0.0_f32, 1.0)], &[1]);
        crot(1, &mut x, 1, &mut y, 1, 0.0, s);
        // x := 0*x + s*y = i * i = -1.
        assert_eq!(x.get_data(), &[Complex::new(-1.0, 0.0)]);
        // y := 0*y - conj(s)*x = -(-i)*1 = i.
        assert_eq!(y.get_data(), &[Complex::new(0.0, 1.0)]);
    }

    /// `CSROT`/`ZDROT` rotate complex vectors with a real `c`/`s` - the `(2,
    /// 1)` conjugation is a no-op since `s` has no imaginary part, so this
    /// is exactly the real-rotation arithmetic applied to each complex
    /// entry's real and imaginary parts independently.
    #[test]
    fn real_rotation_on_complex_vectors() {
        let mut x = FortranArray::new(&[Complex::new(2.0_f32, 1.0)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(6.0_f32, -2.0)], &[1]);
        csrot(1, &mut x, 1, &mut y, 1, 0.5, 0.5);
        // x := 0.5*(2+i) + 0.5*(6-2i) = (1+0.5i) + (3-i) = 4-0.5i
        assert_eq!(x.get_data(), &[Complex::new(4.0, -0.5)]);
        // y := 0.5*(6-2i) - 0.5*(2+i) = (3-i) - (1+0.5i) = 2-1.5i
        assert_eq!(y.get_data(), &[Complex::new(2.0, -1.5)]);
    }

    /// `ZDROT` is `CSROT`'s double-precision counterpart.
    #[test]
    fn zdrot_matches_csrot_arithmetic() {
        let mut x = FortranArray::new(&[Complex::new(1.0_f64, 0.0)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(0.0_f64, 1.0)], &[1]);
        zdrot(1, &mut x, 1, &mut y, 1, 0.0, 1.0);
        // x := 0*x + 1*y = i
        assert_eq!(x.get_data(), &[Complex::new(0.0, 1.0)]);
        // y := 0*y - 1*x = -1
        assert_eq!(y.get_data(), &[Complex::new(-1.0, 0.0)]);
    }

    /// A non-positive length is a no-op.
    #[test]
    fn zero_length_leaves_everything_alone() {
        let mut x = FortranArray::new(&[7.0_f64], &[1]);
        let mut y = FortranArray::new(&[8.0_f64], &[1]);
        drot(0, &mut x, 1, &mut y, 1, 0.5, 0.5);
        assert_eq!(x.get_data(), &[7.0]);
        assert_eq!(y.get_data(), &[8.0]);
    }

    /// Negative strides walk the vectors from opposite ends; the pairing still
    /// lines element `i` of one against element `i` of the other.
    #[test]
    fn negative_strides_pair_correctly() {
        // c = 1, s = 1: x_i := x_i + y_i, y_i := y_i - x_i (original x).
        let mut x = FortranArray::new(&[1.0, 2.0_f64], &[2]);
        let mut y = FortranArray::new(&[10.0, 20.0_f64], &[2]);
        drot(2, &mut x, -1, &mut y, -1, 1.0, 1.0);
        assert_eq!(x.get_data(), &[11.0, 22.0]);
        assert_eq!(y.get_data(), &[9.0, 18.0]);
    }
}
