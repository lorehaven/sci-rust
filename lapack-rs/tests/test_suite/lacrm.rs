//! Unit tests for `lacrm`, with the expected product hand-computed by
//! ordinary matrix multiplication.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lacrm::{clacrm, zlacrm};
    use num_core::complex::Complex;

    /// `A = [[1+2i, 3+4i], [5+6i, 7+8i]]`, `B = [[2, 1], [0, 3]]`.
    /// `C = A*B`:
    /// - `C[0][0] = (1+2i)*2 + (3+4i)*0 = 2+4i`
    /// - `C[1][0] = (5+6i)*2 + (7+8i)*0 = 10+12i`
    /// - `C[0][1] = (1+2i)*1 + (3+4i)*3 = 10+14i`
    /// - `C[1][1] = (5+6i)*1 + (7+8i)*3 = 26+30i`
    #[test]
    fn hand_computed_two_by_two() {
        let a = FortranArray::new(
            &[
                Complex::new(1.0_f64, 2.0),
                Complex::new(5.0, 6.0),
                Complex::new(3.0, 4.0),
                Complex::new(7.0, 8.0),
            ],
            &[2, 2],
        );
        let b = FortranArray::new(&[2.0_f64, 0.0, 1.0, 3.0], &[2, 2]);
        let mut c = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 4], &[2, 2]);
        let mut rwork = FortranArray::new(&[0.0_f64; 8], &[8]);

        zlacrm(2, 2, &a, 2, &b, 2, &mut c, 2, &mut rwork);

        let data = c.get_data();
        assert_eq!(data[0], Complex::new(2.0, 4.0));
        assert_eq!(data[1], Complex::new(10.0, 12.0));
        assert_eq!(data[2], Complex::new(10.0, 14.0));
        assert_eq!(data[3], Complex::new(26.0, 30.0));
    }

    /// `B = I` leaves `A` unchanged.
    #[test]
    fn identity_b_is_a_no_op() {
        let a = FortranArray::new(
            &[Complex::new(1.0_f64, -1.0), Complex::new(2.0, 3.0)],
            &[2, 1],
        );
        let b = FortranArray::new(&[1.0_f64], &[1, 1]);
        let mut c = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 2], &[2, 1]);
        let mut rwork = FortranArray::new(&[0.0_f64; 4], &[4]);

        zlacrm(2, 1, &a, 2, &b, 1, &mut c, 2, &mut rwork);

        assert_eq!(c.get_data(), a.get_data());
    }

    /// `clacrm` is `zlacrm`'s single-precision counterpart.
    #[test]
    fn single_precision_form() {
        let a = FortranArray::new(
            &[Complex::new(1.0_f32, 2.0), Complex::new(3.0, 4.0)],
            &[1, 2],
        );
        let b = FortranArray::new(&[2.0_f32, 0.0, 0.0, 2.0], &[2, 2]);
        let mut c = FortranArray::new(&[Complex::new(0.0_f32, 0.0); 2], &[1, 2]);
        let mut rwork = FortranArray::new(&[0.0_f32; 4], &[4]);

        clacrm(1, 2, &a, 1, &b, 2, &mut c, 1, &mut rwork);

        // B = 2*I, so C = 2*A.
        assert_eq!(c.get_data()[0], Complex::new(2.0, 4.0));
        assert_eq!(c.get_data()[1], Complex::new(6.0, 8.0));
    }

    /// A non-positive `m` or `n` is a no-op (matching the reference's
    /// quick return).
    #[test]
    fn zero_dimension_leaves_c_untouched() {
        let a = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1, 1]);
        let b = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut c = FortranArray::new(&[Complex::new(9.0_f64, 9.0)], &[1, 1]);
        let mut rwork = FortranArray::new(&[0.0_f64; 2], &[2]);
        zlacrm(0, 1, &a, 1, &b, 1, &mut c, 1, &mut rwork);
        assert_eq!(c.get_data()[0], Complex::new(9.0, 9.0));
    }
}
