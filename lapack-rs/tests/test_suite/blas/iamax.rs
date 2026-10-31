#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::iamax::*;

    /// Ground truth from reference BLAS ISAMAX over [1,-2,3,-4,5,-6]: the
    /// largest magnitude is |-6| at 1-based index 6.
    #[test]
    fn test_real_finds_largest_magnitude() {
        let x = FortranArray::new(&[1.0_f32, -2., 3., -4., 5., -6.], &[6]);
        assert_eq!(isamax(6, &x, 1), 6);
    }

    /// The comparison is strictly greater, so a tie resolves to the first.
    #[test]
    fn test_ties_resolve_to_the_first_element() {
        let x = FortranArray::new(&[2.0_f64, -2., 2.], &[3]);
        assert_eq!(idamax(3, &x, 1), 1);
    }

    /// The returned index counts elements visited, not array positions: with
    /// incx=2 over [1,9,3,9,5] the visited elements are 1,3,5 and the largest
    /// of those is the third one visited.
    #[test]
    fn test_index_counts_visited_elements_not_offsets() {
        let x = FortranArray::new(&[1.0_f32, 9., 3., 9., 5.], &[5]);
        assert_eq!(isamax(3, &x, 2), 3);
    }

    /// Out-of-range arguments return 0, which is not a valid 1-based index.
    #[test]
    fn test_degenerate_arguments_return_zero() {
        let x = FortranArray::new(&[1.0_f32, 2.], &[2]);
        assert_eq!(isamax(0, &x, 1), 0);
        assert_eq!(isamax(2, &x, 0), 0);
        assert_eq!(isamax(2, &x, -1), 0);
    }

    #[test]
    fn test_single_element_is_always_index_one() {
        let x = FortranArray::new(&[-5.0_f32], &[1]);
        assert_eq!(isamax(1, &x, 1), 1);
    }

    /// Ground truth from reference BLAS ICAMAX. The measure is |Re| + |Im|,
    /// so (3,-4) scores 7 and beats (1,1) at 2 and (0,2) at 2.
    #[test]
    fn test_complex_uses_the_one_norm() {
        let cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(3.0_f32, -4.0),
                num_core::complex::Complex::new(1.0, 1.0),
                num_core::complex::Complex::new(0.0, 2.0),
            ],
            &[3],
        );
        assert_eq!(icamax(3, &cx, 1), 1);
    }

    /// A NaN outranks everything, including an infinity earlier in the vector.
    #[test]
    fn test_nan_wins_over_infinity() {
        let cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 1.0),
                num_core::complex::Complex::new(f32::INFINITY, 0.0),
                num_core::complex::Complex::new(f32::NAN, 0.0),
            ],
            &[3],
        );
        assert_eq!(icamax(3, &cx, 1), 3);
    }

    /// With no NaN present, the infinity wins.
    #[test]
    fn test_infinity_wins_when_no_nan_follows() {
        let cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f64, 1.0),
                num_core::complex::Complex::new(f64::INFINITY, 0.0),
                num_core::complex::Complex::new(5.0, 5.0),
            ],
            &[3],
        );
        assert_eq!(izamax(3, &cx, 1), 2);
    }

    /// Elements whose 1-norm overflows drive the reference into its
    /// quarter-scale comparison path; the larger one must still win.
    #[test]
    fn test_overflowing_one_norm_still_compares_correctly() {
        let cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 1.0),
                num_core::complex::Complex::new(f32::MAX, f32::MAX),
                num_core::complex::Complex::new(f32::MAX, 0.0),
            ],
            &[3],
        );
        // Element 2 has the larger magnitude of the two overflowing entries.
        assert_eq!(icamax(3, &cx, 1), 2);
    }
}
