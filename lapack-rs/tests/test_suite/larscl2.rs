#[cfg(test)]
mod tests {
    use rstest::{rstest, fixture};

    use fortran_array::prelude::*;
    use lapack_rs::larscl2::*;
    use crate::shared::convert::convert;

    type LarsclFn<N> = fn(
        i32, 
        i32,
        &FortranArray<N>,
        &mut FortranArray<N>,
        i32,
    );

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
    fn test_valid_input<N: Number + num::NumCast>(
        #[from(valid_d)] d: FortranArray<f32>,
        #[from(valid_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N>,
    ) {
        let d = convert::<f32, N>(&d);
        let mut x = convert::<f32, N>(&x);
        let x_orig = x.clone();
        larscl_fn(2, 2, &d, &mut x, 2);
        for j in 1..3 {
            for i in 1..2 {
                assert_eq!(x[(i, j)], x_orig[(i, j)] / d[i]);
            }
        }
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
    #[should_panic(expected = "Diagonal vector d length must be at least m")]
    fn test_invalid_d_length<N: Number + num::NumCast>(
        #[from(invalid_d_length_d)] d: FortranArray<f32>,
        #[from(invalid_d_length_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N>,
    ) {
        let d = convert::<f32, N>(&d);
        let mut x = convert::<f32, N>(&x);
        larscl_fn(2, 2, &d, &mut x, 2);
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
    #[should_panic(expected = "Matrix x length must be at least ldx * n")]
    fn test_invalid_x_length<N: Number + num::NumCast>(
        #[from(invalid_x_length_d)] d: FortranArray<f32>,
        #[from(invalid_x_length_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N>,
    ) {
        let d = convert::<f32, N>(&d);
        let mut x = convert::<f32, N>(&x);
        larscl_fn(2, 2, &d, &mut x, 2);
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
    #[should_panic(expected = "Leading dimension ldx must be at least m")]
    fn test_invalid_ldx<N: Number + num::NumCast>(
        #[from(invalid_ldx_d)] d: FortranArray<f32>,
        #[from(invalid_ldx_x)] x: FortranArray<f32>,
        #[case] larscl_fn: LarsclFn<N>,
    ) {
        let d = convert::<f32, N>(&d);
        let mut x = convert::<f32, N>(&x);
        larscl_fn(2, 2, &d, &mut x, 1);
    }

    #[rstest]
    #[case::f32_larscl2(slarscl2)]
    #[case::f64_larscl2(dlarscl2)]
    #[case::c32_larscl2(clarscl2)]
    #[case::c64_larscl2(zlarscl2)]
    fn test_empty_matrix<N: Number + num::NumCast>(
        #[case] larscl_fn: LarsclFn<N>,
    ) {
        let empty = FortranArray::<f32>::empty();
        let d = convert::<f32, N>(&empty);
        let mut x = convert::<f32, N>(&empty);
        larscl_fn(0, 0, &d, &mut x, 0);
        assert_eq!(x.len(), 0);
    }
}
