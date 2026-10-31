#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::larscl2::*;

    /// `N` is the matrix element type, `R` the element type of the scaling
    /// vector `d`. LAPACK scales a complex matrix by a *real* diagonal, so for
    /// the complex variants `R` is the corresponding real type, not `N`.
    type LarsclFn<N, R> =
        fn(i32, i32, &FortranArray<R>, &mut FortranArray<N>, i32) -> lapack_rs::error::Result<()>;

    #[fixture]
    fn valid_d() -> FortranArray<f32> {
        FortranArray::new(&[1., 2.], &[2])
    }

    #[fixture]
    fn valid_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3])
    }

    #[rstest]
    #[case::f32_larscl2(slarscl2)]
    #[case::f64_larscl2(dlarscl2)]
    #[case::c32_larscl2(clarscl2)]
    #[case::c64_larscl2(zlarscl2)]
    fn test_valid_input<
        N: Number + num_core::NumCast + core::ops::Div<R, Output = N>,
        R: Number + num_core::NumCast,
    >(
        #[from(valid_d)] d: FortranArray<f32>,
        #[from(valid_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N, R>,
    ) {
        let d = convert::<f32, R>(&d);
        let mut x = convert::<f32, N>(&x);
        let x_orig = x.clone();
        // Scale the whole m-by-n matrix: every row and every column.
        larscl_fn(2, 3, &d, &mut x, 2).expect("valid arguments");
        for j in 1..=3 {
            for i in 1..=2 {
                assert_eq!(x[(i, j)], x_orig[(i, j)] / d[i]);
            }
        }
    }

    /// Ground truth from reference LAPACK SLARSCL2:
    /// m=2, n=3, d=[1,2], x=[1..6] (ldx=2) => [1,1,3,2,5,3].
    #[rstest]
    #[case::f32_larscl2(slarscl2)]
    #[case::f64_larscl2(dlarscl2)]
    #[case::c32_larscl2(clarscl2)]
    #[case::c64_larscl2(zlarscl2)]
    fn test_matches_reference_lapack<
        N: Number + num_core::NumCast,
        R: Number + num_core::NumCast,
    >(
        #[from(valid_d)] d: FortranArray<f32>,
        #[from(valid_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N, R>,
    ) {
        let d = convert::<f32, R>(&d);
        let mut x = convert::<f32, N>(&x);
        let expected = convert::<f32, N>(&FortranArray::new(&[1., 1., 3., 2., 5., 3.], &[2, 3]));
        larscl_fn(2, 3, &d, &mut x, 2).expect("valid arguments");
        assert_eq!(x, expected);
    }

    #[fixture]
    fn invalid_d_length_d() -> FortranArray<f32> {
        FortranArray::new(&[1.], &[1])
    }

    #[fixture]
    fn invalid_d_length_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4.], &[2, 2])
    }

    #[rstest]
    #[case::f32_larscl2(slarscl2)]
    #[case::f64_larscl2(dlarscl2)]
    #[case::c32_larscl2(clarscl2)]
    #[case::c64_larscl2(zlarscl2)]
    fn test_invalid_d_length<N: Number + num_core::NumCast, R: Number + num_core::NumCast>(
        #[from(invalid_d_length_d)] d: FortranArray<f32>,
        #[from(invalid_d_length_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N, R>,
    ) {
        let d = convert::<f32, R>(&d);
        let mut x = convert::<f32, N>(&x);
        let err = larscl_fn(2, 2, &d, &mut x, 2).expect_err("D is too short");
        assert_eq!(err.position(), 3);
        assert_eq!(err.info(), -3);
    }

    #[fixture]
    fn invalid_x_length_d() -> FortranArray<f32> {
        FortranArray::new(&[1., 2.], &[2])
    }

    #[fixture]
    fn invalid_x_length_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2.], &[1, 2])
    }

    #[rstest]
    #[case::f32_larscl2(slarscl2)]
    #[case::f64_larscl2(dlarscl2)]
    #[case::c32_larscl2(clarscl2)]
    #[case::c64_larscl2(zlarscl2)]
    fn test_invalid_x_length<N: Number + num_core::NumCast, R: Number + num_core::NumCast>(
        #[from(invalid_x_length_d)] d: FortranArray<f32>,
        #[from(invalid_x_length_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N, R>,
    ) {
        let d = convert::<f32, R>(&d);
        let mut x = convert::<f32, N>(&x);
        let err = larscl_fn(2, 2, &d, &mut x, 2).expect_err("X is too short");
        assert_eq!(err.position(), 4);
    }

    #[fixture]
    fn invalid_ldx_d() -> FortranArray<f32> {
        FortranArray::new(&[1., 2.], &[2])
    }

    #[fixture]
    fn invalid_ldx_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4.], &[2, 2])
    }

    #[rstest]
    #[case::f32_larscl2(slarscl2)]
    #[case::f64_larscl2(dlarscl2)]
    #[case::c32_larscl2(clarscl2)]
    #[case::c64_larscl2(zlarscl2)]
    fn test_invalid_ldx<N: Number + num_core::NumCast, R: Number + num_core::NumCast>(
        #[from(invalid_ldx_d)] d: FortranArray<f32>,
        #[from(invalid_ldx_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N, R>,
    ) {
        let d = convert::<f32, R>(&d);
        let mut x = convert::<f32, N>(&x);
        let err = larscl_fn(2, 2, &d, &mut x, 1).expect_err("LDX is below M");
        assert_eq!(err.position(), 5);
        assert_eq!(err.info(), -5, "must reproduce the reference INFO value");
    }

    #[rstest]
    #[case::f32_larscl2(slarscl2)]
    #[case::f64_larscl2(dlarscl2)]
    #[case::c32_larscl2(clarscl2)]
    #[case::c64_larscl2(zlarscl2)]
    fn test_empty_matrix<N: Number + num_core::NumCast, R: Number + num_core::NumCast>(
        #[case] larscl_fn: LarsclFn<N, R>,
    ) {
        let empty = FortranArray::<f32>::empty();
        let d = convert::<f32, R>(&empty);
        let mut x = convert::<f32, N>(&empty);
        larscl_fn(0, 0, &d, &mut x, 0).expect("valid arguments");
        assert_eq!(x.len(), 0);
    }

    /// Ground truth from reference LAPACK CLARSCL2 with m=3, n=2, ldx=3.
    ///
    /// `d` is REAL while `x` is COMPLEX -- this test exists to pin that
    /// signature, which is easy to get wrong by making `d` complex too.
    #[test]
    fn test_complex_matrix_scaled_by_real_diagonal() {
        let d = FortranArray::new(&[2.0_f32, -4.0, 0.5], &[3]);
        let mut x = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 2.0),
                num_core::complex::Complex::new(3.0, -1.0),
                num_core::complex::Complex::new(0.5, 0.25),
                num_core::complex::Complex::new(-2.0, 1.5),
                num_core::complex::Complex::new(4.0, 4.0),
                num_core::complex::Complex::new(-0.5, -1.0),
            ],
            &[3, 2],
        );
        let expected = FortranArray::new(
            &[
                num_core::complex::Complex::new(0.5_f32, 1.0),
                num_core::complex::Complex::new(-0.75, 0.25),
                num_core::complex::Complex::new(1.0, 0.5),
                num_core::complex::Complex::new(-1.0, 0.75),
                num_core::complex::Complex::new(-1.0, -1.0),
                num_core::complex::Complex::new(-1.0, -2.0),
            ],
            &[3, 2],
        );

        clarscl2(3, 2, &d, &mut x, 3).expect("valid arguments");
        assert_eq!(x, expected);
    }
}
