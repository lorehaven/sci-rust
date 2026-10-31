#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lacgv::*;

    /// Ground truth from reference LAPACK CLACGV.
    #[test]
    fn conjugates_every_element() {
        let mut cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 2.0),
                num_core::complex::Complex::new(3.0, -4.0),
                num_core::complex::Complex::new(0.0, 5.0),
            ],
            &[3],
        );
        clacgv(3, &mut cx, 1);

        assert_eq!(
            cx,
            FortranArray::new(
                &[
                    num_core::complex::Complex::new(1.0_f32, -2.0),
                    num_core::complex::Complex::new(3.0, 4.0),
                    num_core::complex::Complex::new(0.0, -5.0),
                ],
                &[3],
            )
        );
    }

    /// With a stride of 2 only every other element is touched.
    #[test]
    fn strided_conjugation_skips_elements() {
        let untouched = num_core::complex::Complex::new(9.0_f64, 9.0);
        let mut cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f64, 1.0),
                untouched,
                num_core::complex::Complex::new(2.0, 2.0),
            ],
            &[3],
        );
        zlacgv(2, &mut cx, 2);

        assert_eq!(cx[1_i32], num_core::complex::Complex::new(1.0, -1.0));
        assert_eq!(
            cx[2_i32], untouched,
            "the skipped element must be unchanged"
        );
        assert_eq!(cx[3_i32], num_core::complex::Complex::new(2.0, -2.0));
    }

    /// Conjugating twice is the identity.
    #[test]
    fn conjugation_is_an_involution() {
        let original = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.5_f64, -2.5),
                num_core::complex::Complex::new(-3.0, 4.0),
            ],
            &[2],
        );
        let mut cx = original.clone();
        zlacgv(2, &mut cx, 1);
        zlacgv(2, &mut cx, 1);
        assert_eq!(cx, original);
    }

    #[test]
    fn zero_length_is_a_no_op() {
        let original = FortranArray::new(&[num_core::complex::Complex::new(1.0_f32, 2.0)], &[1]);
        let mut cx = original.clone();
        clacgv(0, &mut cx, 1);
        assert_eq!(cx, original);
    }
}
