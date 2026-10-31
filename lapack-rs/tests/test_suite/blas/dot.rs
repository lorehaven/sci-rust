#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::blas::dot::*;

    /// Ground truth from reference BLAS SDOT: [1,2,3]·[4,5,6] = 32.
    #[test]
    fn test_real_dot_product() {
        let x = FortranArray::new(&[1.0_f32, 2., 3.], &[3]);
        let y = FortranArray::new(&[4.0_f32, 5., 6.], &[3]);
        assert_eq!(sdot(3, &x, 1, &y, 1), 32.0);
    }

    /// With incy=-1 the second vector is walked backwards:
    /// 1*6 + 2*5 + 3*4 = 28.
    #[test]
    fn test_negative_stride_reverses_one_operand() {
        let x = FortranArray::new(&[1.0_f32, 2., 3.], &[3]);
        let y = FortranArray::new(&[4.0_f32, 5., 6.], &[3]);
        assert_eq!(sdot(3, &x, 1, &y, -1), 28.0);
    }

    #[test]
    fn test_double_precision() {
        let x = FortranArray::new(&[1.0_f64, 2., 3.], &[3]);
        let y = FortranArray::new(&[4.0_f64, 5., 6.], &[3]);
        assert_eq!(ddot(3, &x, 1, &y, 1), 32.0);
    }

    /// Ground truth from reference BLAS DSDOT: single inputs, double
    /// accumulation. [1,2,3]·[1,2,3] = 14, returned as f64.
    #[test]
    fn test_single_inputs_accumulate_in_double() {
        let x = FortranArray::new(&[1.0_f32, 2., 3.], &[3]);
        assert_eq!(dsdot(3, &x, 1, &x, 1), 14.0_f64);
    }

    /// Ground truth from reference BLAS SDSDOT: sb is added at double
    /// precision before the products. 10 + 32 = 42.
    #[test]
    fn test_initial_value_is_included() {
        let x = FortranArray::new(&[1.0_f32, 2., 3.], &[3]);
        let y = FortranArray::new(&[4.0_f32, 5., 6.], &[3]);
        assert_eq!(sdsdot(3, 10.0, &x, 1, &y, 1), 42.0);
    }

    /// The distinguishing property of the two complex forms. Ground truth
    /// from reference BLAS: over [(3,-4), (1,1)],
    /// cdotc conjugates x and gives 27+0i; cdotu does not and gives -7-22i.
    #[test]
    fn test_conjugated_and_unconjugated_forms_differ() {
        let cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(3.0_f32, -4.0),
                num_core::complex::Complex::new(1.0, 1.0),
            ],
            &[2],
        );

        assert_eq!(
            cdotc(2, &cx, 1, &cx, 1),
            num_core::complex::Complex::new(27.0, 0.0)
        );
        assert_eq!(
            cdotu(2, &cx, 1, &cx, 1),
            num_core::complex::Complex::new(-7.0, -22.0)
        );
    }

    #[test]
    fn test_double_precision_complex_forms_differ() {
        let cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(3.0_f64, -4.0),
                num_core::complex::Complex::new(1.0, 1.0),
            ],
            &[2],
        );
        assert_eq!(
            zdotc(2, &cx, 1, &cx, 1),
            num_core::complex::Complex::new(27.0, 0.0)
        );
        assert_eq!(
            zdotu(2, &cx, 1, &cx, 1),
            num_core::complex::Complex::new(-7.0, -22.0)
        );
    }

    #[test]
    fn test_zero_length_is_zero() {
        let x = FortranArray::new(&[1.0_f32, 2.], &[2]);
        assert_eq!(sdot(0, &x, 1, &x, 1), 0.0);
    }
}
