#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::ger::*;
    use num_core::complex::Complex;

    type GerFn<N> = fn(
        i32,
        i32,
        N,
        &FortranArray<N>,
        i32,
        &FortranArray<N>,
        i32,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("scalar conversion failed")
    }

    /// `A := x*yᵀ` starting from a zero matrix, with `x = [1,2]`, `y = [3,4]`.
    /// The outer product `[[3,4],[6,8]]`, column-major `[3,6,4,8]`.
    #[rstest]
    #[case::f32_ger(sger)]
    #[case::f64_ger(dger)]
    #[case::c32_geru(cgeru)]
    #[case::c64_geru(zgeru)]
    fn rank_one_outer_product<N: Number + num_core::NumCast>(#[case] ger_fn: GerFn<N>) {
        let x = convert(&FortranArray::new(&[1., 2.], &[2]));
        let y = convert(&FortranArray::new(&[3., 4.], &[2]));
        let mut a = convert(&FortranArray::new(&[0.; 4], &[2, 2]));

        ger_fn(2, 2, scalar(1.0), &x, 1, &y, 1, &mut a, 2).unwrap();

        assert_eq!(a, convert(&FortranArray::new(&[3., 6., 4., 8.], &[2, 2])));
    }

    /// `alpha` scales and the prior `A` is added to: `2*x*yᵀ + A0`.
    #[rstest]
    #[case::f32_ger(sger)]
    #[case::f64_ger(dger)]
    #[case::c32_geru(cgeru)]
    #[case::c64_geru(zgeru)]
    fn rank_one_with_alpha_and_accumulation<N: Number + num_core::NumCast>(
        #[case] ger_fn: GerFn<N>,
    ) {
        let x = convert(&FortranArray::new(&[1., 2.], &[2]));
        let y = convert(&FortranArray::new(&[3., 4.], &[2]));
        let mut a = convert(&FortranArray::new(&[1., 1., 1., 1.], &[2, 2]));

        ger_fn(2, 2, scalar(2.0), &x, 1, &y, 1, &mut a, 2).unwrap();

        // 2*[3,6,4,8] + [1,1,1,1]
        assert_eq!(a, convert(&FortranArray::new(&[7., 13., 9., 17.], &[2, 2])));
    }

    /// A zero entry in `y` leaves that whole column of `A` untouched — the
    /// reference's `Y(JY) != 0` guard. Here column 2 (y[2] = 0) keeps its
    /// original values.
    #[rstest]
    #[case::f32_ger(sger)]
    #[case::f64_ger(dger)]
    #[case::c32_geru(cgeru)]
    #[case::c64_geru(zgeru)]
    fn zero_in_y_skips_the_column<N: Number + num_core::NumCast>(#[case] ger_fn: GerFn<N>) {
        let x = convert(&FortranArray::new(&[1., 2.], &[2]));
        let y = convert(&FortranArray::new(&[3., 0.], &[2]));
        let mut a = convert(&FortranArray::new(&[5., 6., 7., 8.], &[2, 2]));

        ger_fn(2, 2, scalar(1.0), &x, 1, &y, 1, &mut a, 2).unwrap();

        // Column 1 gets x*3 added; column 2 (y=0) is left as [7,8].
        assert_eq!(a, convert(&FortranArray::new(&[8., 12., 7., 8.], &[2, 2])));
    }

    /// `geru` uses `yᵀ`, `gerc` uses `yᴴ`. With a genuinely complex `y` the two
    /// must differ. `x = [1, i]`, `y = [1+i, 2-i]`.
    #[test]
    fn conjugated_and_unconjugated_updates_differ() {
        let x = FortranArray::new(&[Complex::new(1., 0.), Complex::new(0., 1.)], &[2]);
        let y = FortranArray::new(&[Complex::new(1., 1.), Complex::new(2., -1.)], &[2]);
        let one = Complex::new(1.0_f32, 0.);

        let mut a_u = FortranArray::new(&[Complex::new(0., 0.); 4], &[2, 2]);
        cgeru(2, 2, one, &x, 1, &y, 1, &mut a_u, 2).unwrap();
        assert_eq!(
            a_u,
            FortranArray::new(
                &[
                    Complex::new(1., 1.),
                    Complex::new(-1., 1.),
                    Complex::new(2., -1.),
                    Complex::new(1., 2.)
                ],
                &[2, 2],
            ),
            "unconjugated (yᵀ)",
        );

        let mut a_c = FortranArray::new(&[Complex::new(0., 0.); 4], &[2, 2]);
        cgerc(2, 2, one, &x, 1, &y, 1, &mut a_c, 2).unwrap();
        assert_eq!(
            a_c,
            FortranArray::new(
                &[
                    Complex::new(1., -1.),
                    Complex::new(1., 1.),
                    Complex::new(2., 1.),
                    Complex::new(-1., 2.)
                ],
                &[2, 2],
            ),
            "conjugated (yᴴ)",
        );

        assert_ne!(a_u, a_c);
    }

    /// `alpha = 0` is a documented quick return: `A` is left unchanged.
    #[test]
    fn alpha_zero_is_a_no_op() {
        let x = FortranArray::new(&[1., 2.], &[2]);
        let y = FortranArray::new(&[3., 4.], &[2]);
        let mut a = FortranArray::new(&[5., 6., 7., 8.], &[2, 2]);

        dger(2, 2, 0.0, &x, 1, &y, 1, &mut a, 2).unwrap();

        assert_eq!(a, FortranArray::new(&[5., 6., 7., 8.], &[2, 2]));
    }

    // --- Argument validation --------------------------------------------------

    fn valid_call(m: i32, n: i32, incx: i32, incy: i32, lda: i32) -> lapack_rs::error::Result<()> {
        let x = FortranArray::new(&[0.0_f32; 16], &[16]);
        let y = FortranArray::new(&[0.0_f32; 16], &[16]);
        let mut a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        sger(m, n, 1.0, &x, incx, &y, incy, &mut a, lda)
    }

    #[test]
    fn negative_m_is_rejected_at_position_1() {
        assert_eq!(valid_call(-1, 3, 1, 1, 4).unwrap_err().info(), -1);
    }

    #[test]
    fn negative_n_is_rejected_at_position_2() {
        assert_eq!(valid_call(3, -1, 1, 1, 4).unwrap_err().info(), -2);
    }

    #[test]
    fn zero_incx_is_rejected_at_position_5() {
        assert_eq!(valid_call(3, 3, 0, 1, 4).unwrap_err().info(), -5);
    }

    #[test]
    fn zero_incy_is_rejected_at_position_7() {
        assert_eq!(valid_call(3, 3, 1, 0, 4).unwrap_err().info(), -7);
    }

    #[test]
    fn small_lda_is_rejected_at_position_9() {
        // LDA must be at least max(1, M); M = 4 here, so LDA = 3 is too small.
        assert_eq!(valid_call(4, 3, 1, 1, 3).unwrap_err().info(), -9);
    }
}
